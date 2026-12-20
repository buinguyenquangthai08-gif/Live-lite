use bytes::{BufMut, Bytes, BytesMut};
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use jni::objects::{JByteBuffer, JClass, JString};
use jni::sys::{jboolean, jint, jlong, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use rml_rtmp::handshake::{Handshake, HandshakeProcessResult, PeerType};
use rml_rtmp::sessions::{
    ClientSession, ClientSessionConfig, ClientSessionEvent, ClientSessionResult,
    PublishRequestType,
};
use rml_rtmp::time::RtmpTimestamp;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

enum Packet {
    VideoSeq(Bytes),
    AudioSeq(Bytes),
    Video { flv_body: Bytes, ts_ms: u32, keyframe: bool },
    Audio { flv_body: Bytes, ts_ms: u32 },
    Stop,
}

struct Engine {
    tx: Sender<Packet>,
    running: Arc<AtomicBool>,
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);

fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let start = if i + 3 < data.len() && data[i..i + 4] == [0, 0, 0, 1] {
            i += 4;
            i
        } else if i + 2 < data.len() && data[i..i + 3] == [0, 0, 1] {
            i += 3;
            i
        } else {
            i += 1;
            continue;
        };
        let mut end = start;
        while end < data.len() {
            if (end + 3 < data.len() && data[end..end + 4] == [0, 0, 0, 1])
                || (end + 2 < data.len() && data[end..end + 3] == [0, 0, 1])
            {
                break;
            }
            end += 1;
        }
        if end > start {
            nalus.push(&data[start..end]);
        }
        i = end;
    }
    nalus
}

fn build_avc_seq_header(nalus: &[&[u8]]) -> Option<Bytes> {
    let sps = nalus.iter().find(|n| (n[0] & 0x1F) == 7)?;
    let pps = nalus.iter().find(|n| (n[0] & 0x1F) == 8)?;
    if sps.len() < 4 {
        return None;
    }
    let mut out = BytesMut::with_capacity(16 + sps.len() + pps.len());
    out.put_slice(&[0x17, 0x00, 0x00, 0x00, 0x00]);
    out.put_u8(0x01);
    out.put_slice(&sps[1..4]);
    out.put_u8(0xFF);
    out.put_u8(0xE1);
    out.put_u16(sps.len() as u16);
    out.put_slice(sps);
    out.put_u8(0x01);
    out.put_u16(pps.len() as u16);
    out.put_slice(pps);
    Some(out.freeze())
}

fn pack_avc_nalus(nalus: &[&[u8]], keyframe: bool) -> Option<Bytes> {
    let media: Vec<&[u8]> = nalus
        .iter()
        .copied()
        .filter(|n| {
            let t = n[0] & 0x1F;
            t != 7 && t != 8
        })
        .collect();
    if media.is_empty() {
        return None;
    }
    let total: usize = media.iter().map(|n| 4 + n.len()).sum();
    let mut out = BytesMut::with_capacity(5 + total);
    out.put_u8(if keyframe { 0x17 } else { 0x27 });
    out.put_slice(&[0x01, 0x00, 0x00, 0x00]);
    for n in media {
        out.put_u32(n.len() as u32);
        out.put_slice(n);
    }
    Some(out.freeze())
}

fn parse_server_url(server_url: &str) -> Option<(String, String)> {
    let cleaned = server_url.trim().trim_end_matches('/');
    let rest = cleaned.strip_prefix("rtmp://")?;
    let (host_part, app_part) = rest.split_once('/')?;
    let host_port = if host_part.contains(':') {
        host_part.to_string()
    } else {
        format!("{host_part}:1935")
    };
    Some((host_port, app_part.to_string()))
}

fn run_rtmp_loop(
    host_port: String,
    app: String,
    key: String,
    rx: Receiver<Packet>,
    running: Arc<AtomicBool>,
) {
    let Ok(mut stream) = TcpStream::connect(&host_port) else {
        running.store(false, Ordering::Relaxed);
        return;
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(5)));

    let mut handshake = Handshake::new(PeerType::Client);
    if let Ok(p0_p1) = handshake.generate_outbound_p0_and_p1() {
        if stream.write_all(&p0_p1).is_err() {
            return;
        }
    }

    let mut read_buf = [0u8; 4096];
    let mut leftover = Vec::new();
    loop {
        if !running.load(Ordering::Relaxed) {
            return;
        }
        match stream.read(&mut read_buf) {
            Ok(0) => return,
            Ok(n) => match handshake.process_bytes(&read_buf[..n]) {
                Ok(HandshakeProcessResult::InProgress { response_bytes }) => {
                    if stream.write_all(&response_bytes).is_err() {
                        return;
                    }
                }
                Ok(HandshakeProcessResult::Completed {
                    response_bytes,
                    remaining_bytes,
                }) => {
                    if stream.write_all(&response_bytes).is_err() {
                        return;
                    }
                    leftover = remaining_bytes;
                    break;
                }
                Err(_) => return,
            },
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                continue;
            }
            Err(_) => return,
        }
    }

    let Ok((mut session, init_res)) = ClientSession::new(ClientSessionConfig::new()) else {
        return;
    };
    for res in init_res {
        if let ClientSessionResult::OutboundResponse(pkt) = res {
            if stream.write_all(&pkt.bytes).is_err() {
                return;
            }
        }
    }
    if let Ok(ClientSessionResult::OutboundResponse(pkt)) = session.request_connection(app) {
        if stream.write_all(&pkt.bytes).is_err() {
            return;
        }
    }

    let mut publishing = false;
    let mut video_seq_cache: Option<Bytes> = None;
    let mut audio_seq_cache: Option<Bytes> = None;
    let mut seq_flushed = false;

    let mut handle_results = |results: Vec<ClientSessionResult>,
                              sess: &mut ClientSession,
                              sock: &mut TcpStream,
                              pub_flag: &mut bool|
     -> bool {
        for r in results {
            match r {
                ClientSessionResult::OutboundResponse(pkt) => {
                    if sock.write_all(&pkt.bytes).is_err() {
                        return false;
                    }
                }
                ClientSessionResult::RaisedEvent(ev) => match ev {
                    ClientSessionEvent::ConnectionRequestAccepted => {
                        if let Ok(ClientSessionResult::OutboundResponse(p)) =
                            sess.request_publishing(key.clone(), PublishRequestType::Live)
                        {
                            if sock.write_all(&p.bytes).is_err() {
                                return false;
                            }
                        }
                    }
                    ClientSessionEvent::PublishRequestAccepted => *pub_flag = true,
                    _ => {}
                },
                _ => {}
            }
        }
        true
    };

    if !leftover.is_empty() {
        if let Ok(res) = session.handle_input(&leftover) {
            if !handle_results(res, &mut session, &mut stream, &mut publishing) {
                return;
            }
        }
    }

    while running.load(Ordering::Relaxed) {
        match stream.read(&mut read_buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Ok(res) = session.handle_input(&read_buf[..n]) {
                    if !handle_results(res, &mut session, &mut stream, &mut publishing) {
                        break;
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {}
            Err(_) => break,
        }

        if publishing && !seq_flushed {
            if let Some(ref vseq) = video_seq_cache {
                if let Ok(ClientSessionResult::OutboundResponse(p)) =
                    session.publish_video_data(vseq.clone(), RtmpTimestamp::new(0), false)
                {
                    if stream.write_all(&p.bytes).is_err() {
                        break;
                    }
                }
            }
            if let Some(ref aseq) = audio_seq_cache {
                if let Ok(ClientSessionResult::OutboundResponse(p)) =
                    session.publish_audio_data(aseq.clone(), RtmpTimestamp::new(0), false)
                {
                    if stream.write_all(&p.bytes).is_err() {
                        break;
                    }
                }
            }
            seq_flushed = true;
        }

        while let Ok(pkt) = rx.try_recv() {
            match pkt {
                Packet::Stop => {
                    running.store(false, Ordering::Relaxed);
                    return;
                }
                Packet::VideoSeq(seq) => {
                    video_seq_cache = Some(seq.clone());
                    if publishing {
                        if let Ok(ClientSessionResult::OutboundResponse(p)) =
                            session.publish_video_data(seq, RtmpTimestamp::new(0), false)
                        {
                            if stream.write_all(&p.bytes).is_err() {
                                return;
                            }
                        }
                    }
                }
                Packet::AudioSeq(seq) => {
                    audio_seq_cache = Some(seq.clone());
                    if publishing {
                        if let Ok(ClientSessionResult::OutboundResponse(p)) =
                            session.publish_audio_data(seq, RtmpTimestamp::new(0), false)
                        {
                            if stream.write_all(&p.bytes).is_err() {
                                return;
                            }
                        }
                    }
                }
                Packet::Video {
                    flv_body,
                    ts_ms,
                    keyframe,
                } if publishing => {
                    if let Ok(ClientSessionResult::OutboundResponse(p)) = session
                        .publish_video_data(flv_body, RtmpTimestamp::new(ts_ms), !keyframe)
                    {
                        if stream.write_all(&p.bytes).is_err() {
                            return;
                        }
                    }
                }
                Packet::Audio { flv_body, ts_ms } if publishing => {
                    if let Ok(ClientSessionResult::OutboundResponse(p)) =
                        session.publish_audio_data(flv_body, RtmpTimestamp::new(ts_ms), true)
                    {
                        if stream.write_all(&p.bytes).is_err() {
                            return;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    running.store(false, Ordering::Relaxed);
}

#[no_mangle]
pub extern "system" fn Java_com_tinylive_NativeBridge_start(
    mut env: JNIEnv,
    _class: JClass,
    server_url: JString,
    stream_key: JString,
) -> jboolean {
    let server: String = match env.get_string(&server_url) {
        Ok(s) => s.into(),
        Err(_) => return JNI_FALSE,
    };
    let key: String = match env.get_string(&stream_key) {
        Ok(s) => s.into(),
        Err(_) => return JNI_FALSE,
    };
    let Some((host, app)) = parse_server_url(&server) else {
        return JNI_FALSE;
    };
    let key = key.trim().trim_start_matches('/').to_string();
    if key.is_empty() {
        return JNI_FALSE;
    }

    let (tx, rx) = bounded::<Packet>(60);
    let running = Arc::new(AtomicBool::new(true));
    let r_clone = running.clone();

    thread::spawn(move || run_rtmp_loop(host, app, key, rx, r_clone));

    *ENGINE.lock().unwrap() = Some(Engine { tx, running });
    JNI_TRUE
}

#[no_mangle]
pub extern "system" fn Java_com_tinylive_NativeBridge_pushVideo(
    env: JNIEnv,
    _class: JClass,
    buf: JByteBuffer,
    offset: jint,
    size: jint,
    ts_ms: jlong,
    flags: jint,
) {
    let Ok(ptr) = env.get_direct_buffer_address(&buf) else {
        return;
    };
    let raw = unsafe { std::slice::from_raw_parts(ptr.add(offset as usize), size as usize) };
    let is_config = (flags & 2) != 0;
    let is_key = (flags & 1) != 0;
    let nalus = split_annex_b(raw);
    if nalus.is_empty() {
        return;
    }

    if let Some(eng) = ENGINE.lock().unwrap().as_ref() {
        if let Some(seq) = build_avc_seq_header(&nalus) {
            let _ = eng.tx.try_send(Packet::VideoSeq(seq));
        }
        if !is_config {
            if let Some(flv_body) = pack_avc_nalus(&nalus, is_key) {
                let pkt = Packet::Video {
                    flv_body,
                    ts_ms: ts_ms as u32,
                    keyframe: is_key,
                };
                if let Err(TrySendError::Full(_)) = eng.tx.try_send(pkt) {}
            }
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_tinylive_NativeBridge_pushAudio(
    env: JNIEnv,
    _class: JClass,
    buf: JByteBuffer,
    offset: jint,
    size: jint,
    ts_ms: jlong,
    is_config: jboolean,
) {
    let Ok(ptr) = env.get_direct_buffer_address(&buf) else {
        return;
    };
    let raw = unsafe { std::slice::from_raw_parts(ptr.add(offset as usize), size as usize) };
    let mut out = BytesMut::with_capacity(2 + raw.len());
    out.put_u8(0xAF);
    out.put_u8(if is_config != 0 { 0x00 } else { 0x01 });
    out.put_slice(raw);
    let data = out.freeze();

    if let Some(eng) = ENGINE.lock().unwrap().as_ref() {
        let pkt = if is_config != 0 {
            Packet::AudioSeq(data)
        } else {
            Packet::Audio {
                flv_body: data,
                ts_ms: ts_ms as u32,
            }
        };
        let _ = eng.tx.try_send(pkt);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_tinylive_NativeBridge_stop(_env: JNIEnv, _class: JClass) {
    if let Some(eng) = ENGINE.lock().unwrap().take() {
        eng.running.store(false, Ordering::Relaxed);
        let _ = eng.tx.try_send(Packet::Stop);
    }
}
