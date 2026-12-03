//! Headless CLI for deterministic fencing matches, Rayon tournaments,
//! bit-exact FNV-1a replay verification, headless MP4 rendering, and NDJSON stdio IPC matches.

mod video;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sim_core::{
    compute_sparring_input, write_ego_observation, ArmCmd, BoutConfig, FootworkCmd, GuardLine,
    InputState, MatchPhase, MatchState, ReplayLog, SparringMode, Weapon, DEFAULT_BLADE_SEGMENTS,
    MAX_BLADE_SEGMENTS, MIN_BLADE_SEGMENTS, OBS_DIM,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc;
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplayFrameJson {
    tick: u32,
    p1: [i32; 5],
    p2: [i32; 5],
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplayFileJson {
    version: String,
    seed: u64,
    weapon: String,
    score_limit: u8,
    bout_duration_secs: f64,
    /// Elastic blade segment count (omitted for the default 4-segment blade, so older
    /// `FNC1` files without the key load as 4-segment replays).
    #[serde(
        default = "default_blade_segments",
        skip_serializing_if = "is_default_blade_segments"
    )]
    blade_segments: usize,
    final_hash: String,
    scores: [u8; 2],
    frames: Vec<ReplayFrameJson>,
}

fn default_blade_segments() -> usize {
    DEFAULT_BLADE_SEGMENTS
}

fn is_default_blade_segments(n: &usize) -> bool {
    *n == DEFAULT_BLADE_SEGMENTS
}

/// Global `--blade-segments N` flag (applies to `match`, `tournament`, and `ipc-match`;
/// `verify` / `render` always use the segment count recorded in the replay file).
static BLADE_SEGMENTS_FLAG: OnceLock<usize> = OnceLock::new();

fn blade_segments_flag() -> usize {
    *BLADE_SEGMENTS_FLAG.get().unwrap_or(&DEFAULT_BLADE_SEGMENTS)
}

/// Creates a new match honoring the global `--blade-segments` flag.
fn new_match_state(weapon: Weapon, seed: u64) -> MatchState {
    MatchState::with_blade_segments(weapon, seed, blade_segments_flag())
}

fn pack_input(i: InputState) -> [i32; 5] {
    [
        i.footwork as i32,
        i.arm as i32,
        i.line as i32,
        i.wrist_pitch as i32,
        i.wrist_yaw as i32,
    ]
}

fn unpack_input(a: [i32; 5]) -> InputState {
    InputState {
        footwork: FootworkCmd::from_u8(a[0].clamp(0, 5) as u8),
        arm: ArmCmd::from_u8(a[1].clamp(0, 2) as u8),
        line: GuardLine::from_u8(a[2].clamp(0, 4) as u8),
        wrist_pitch: a[3].clamp(-32767, 32767) as i16,
        wrist_yaw: a[4].clamp(-32767, 32767) as i16,
    }
}

fn parse_bot(name: &str) -> SparringMode {
    match name.to_lowercase().as_str() {
        "reactive" | "guard" => SparringMode::ReactiveGuard,
        "aggressive" | "lunger" => SparringMode::AggressiveLunger,
        _ => SparringMode::IdleDummy,
    }
}

fn parse_weapon(name: &str) -> Weapon {
    match name.to_lowercase().as_str() {
        "foil" => Weapon::Foil,
        "sabre" => Weapon::Sabre,
        _ => Weapon::Epee,
    }
}

fn weapon_name(w: Weapon) -> &'static str {
    match w {
        Weapon::Epee => "epee",
        Weapon::Foil => "foil",
        Weapon::Sabre => "sabre",
    }
}

fn save_replay(path: &str, state: &MatchState, log: &ReplayLog) -> io::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = ReplayFileJson {
        version: "FNC1".to_string(),
        seed: state.seed,
        weapon: weapon_name(state.weapon).to_string(),
        score_limit: state.bout_config.score_limit,
        bout_duration_secs: state.bout_config.bout_duration_secs,
        blade_segments: state.blade_segments(),
        final_hash: format!("{:016x}", log.final_hash),
        scores: state.scores,
        frames: log
            .frames
            .iter()
            .map(|f| ReplayFrameJson {
                tick: f.tick,
                p1: pack_input(f.p1_input),
                p2: pack_input(f.p2_input),
            })
            .collect(),
    };
    let json = serde_json::to_string(&file).map_err(io::Error::other)?;
    fs::write(path, json)
}

fn run_single_rust_match(
    p1_bot: SparringMode,
    p2_bot: SparringMode,
    weapon: Weapon,
    seed: u64,
    score_limit: u8,
    max_ticks: u32,
) -> (MatchState, ReplayLog) {
    let mut state = new_match_state(weapon, seed);
    state.bout_config = BoutConfig {
        score_limit,
        bout_duration_secs: (max_ticks as f64) / 60.0,
        ..BoutConfig::default()
    };
    state.bout_clock_secs = state.bout_config.bout_duration_secs;
    let mut log = ReplayLog::new(&state);

    let total_budget = max_ticks
        .saturating_add((state.bout_config.priority_duration_secs * 60.0).ceil() as u32 + 120);
    for _ in 0..total_budget {
        if matches!(state.phase, MatchPhase::MatchOver { .. }) {
            break;
        }
        let i1 = compute_sparring_input(&state, 0, p1_bot);
        let i2 = compute_sparring_input(&state, 1, p2_bot);
        log.record_step(&mut state, i1, i2);
    }
    (state, log)
}

fn cmd_verify(replay_path: &str) -> Result<(), String> {
    let raw = fs::read_to_string(replay_path).map_err(|e| format!("read error: {e}"))?;
    let file: ReplayFileJson =
        serde_json::from_str(&raw).map_err(|e| format!("invalid replay json: {e}"))?;

    let mut state =
        MatchState::with_blade_segments(parse_weapon(&file.weapon), file.seed, file.blade_segments);
    state.bout_config = BoutConfig {
        score_limit: file.score_limit,
        bout_duration_secs: file.bout_duration_secs,
        ..BoutConfig::default()
    };
    state.bout_clock_secs = file.bout_duration_secs;

    for f in &file.frames {
        state.step(unpack_input(f.p1), unpack_input(f.p2));
    }

    let computed = format!("{:016x}", state.state_hash());
    if computed != file.final_hash {
        return Err(format!(
            "HASH MISMATCH for {replay_path}: expected {}, computed {}",
            file.final_hash, computed
        ));
    }
    println!(
        "VERIFIED OK: {} | blade_segments={} | ticks={} | scores={}-{} | hash={}",
        replay_path,
        state.blade_segments(),
        file.frames.len(),
        state.scores[0],
        state.scores[1],
        computed
    );
    Ok(())
}

fn infer_names_from_path(replay_path: &str) -> (String, String) {
    let stem = Path::new(replay_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim_end_matches(".replay.json")
        .trim_end_matches(".json");
    if let Some((left, rest)) = stem.split_once("_vs_") {
        let right = rest.split("_s").next().unwrap_or(rest);
        if !left.is_empty() && !right.is_empty() {
            return (left.to_string(), right.to_string());
        }
    }
    ("P1".to_string(), "P2".to_string())
}

fn cmd_render(
    replay_path: &str,
    out_path: &str,
    p1_name: Option<&str>,
    p2_name: Option<&str>,
    fps: u32,
) -> Result<(), String> {
    let raw = fs::read_to_string(replay_path).map_err(|e| format!("read error: {e}"))?;
    let file: ReplayFileJson =
        serde_json::from_str(&raw).map_err(|e| format!("invalid replay json: {e}"))?;
    let (def_p1, def_p2) = infer_names_from_path(replay_path);
    let opts = video::RenderOptions {
        p1_name: p1_name.map(String::from).unwrap_or(def_p1),
        p2_name: p2_name.map(String::from).unwrap_or(def_p2),
        fps,
    };
    let frames: Vec<(InputState, InputState)> = file
        .frames
        .iter()
        .map(|f| (unpack_input(f.p1), unpack_input(f.p2)))
        .collect();
    video::render_replay_to_mp4(
        parse_weapon(&file.weapon),
        file.seed,
        file.score_limit,
        file.bout_duration_secs,
        file.blade_segments,
        &file.final_hash,
        &frames,
        out_path,
        &opts,
    )
}

#[derive(Serialize)]
struct BotStats {
    wins: u32,
    draws: u32,
    losses: u32,
    touches_for: u32,
    touches_against: u32,
}

fn cmd_tournament(
    bots: &[String],
    seeds: u32,
    score_limit: u8,
    max_ticks: u32,
    out_dir: Option<&str>,
) -> Result<(), String> {
    let mut pairings = Vec::new();
    for i in 0..bots.len() {
        for j in 0..bots.len() {
            if i == j {
                continue;
            }
            for s in 0..seeds {
                pairings.push((i, j, 1000 + (s as u64)));
            }
        }
    }

    struct TournamentMatchResult {
        i: usize,
        j: usize,
        seed: u64,
        scores: [u8; 2],
        maybe_log: Option<ReplayLog>,
        state: MatchState,
    }

    let results: Vec<TournamentMatchResult> = pairings
        .par_iter()
        .map(|&(i, j, seed)| {
            let (st, log) = run_single_rust_match(
                parse_bot(&bots[i]),
                parse_bot(&bots[j]),
                Weapon::Epee,
                seed,
                score_limit,
                max_ticks,
            );
            let keep = if seed == 1000 && out_dir.is_some() {
                Some(log)
            } else {
                None
            };
            TournamentMatchResult {
                i,
                j,
                seed,
                scores: st.scores,
                maybe_log: keep,
                state: st,
            }
        })
        .collect();

    let mut table: BTreeMap<String, BotStats> = bots
        .iter()
        .map(|b| {
            (
                b.clone(),
                BotStats {
                    wins: 0,
                    draws: 0,
                    losses: 0,
                    touches_for: 0,
                    touches_against: 0,
                },
            )
        })
        .collect();

    for r in results {
        let TournamentMatchResult {
            i,
            j,
            seed,
            scores,
            maybe_log,
            state: st,
        } = r;
        if let (Some(dir), Some(log)) = (out_dir, maybe_log) {
            let path = format!("{dir}/{}_vs_{}_s{seed}.replay.json", bots[i], bots[j]);
            let _ = save_replay(&path, &st, &log);
        }
        let winner = st.winner().or_else(|| {
            if scores[0] > scores[1] {
                Some(0)
            } else if scores[1] > scores[0] {
                Some(1)
            } else {
                None
            }
        });
        let s1 = table.get_mut(&bots[i]).unwrap();
        s1.touches_for += scores[0] as u32;
        s1.touches_against += scores[1] as u32;
        match winner {
            Some(0) => s1.wins += 1,
            Some(1) => s1.losses += 1,
            _ => s1.draws += 1,
        }

        let s2 = table.get_mut(&bots[j]).unwrap();
        s2.touches_for += scores[1] as u32;
        s2.touches_against += scores[0] as u32;
        match winner {
            Some(1) => s2.wins += 1,
            Some(0) => s2.losses += 1,
            _ => s2.draws += 1,
        }
    }

    println!(
        "=== Rayon Tournament Results ({} matches) ===",
        pairings.len()
    );
    for (name, st) in &table {
        println!(
            "  {:12} | W:{} D:{} L:{} | TF:{} TA:{}",
            name, st.wins, st.draws, st.losses, st.touches_for, st.touches_against
        );
    }

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let stats_path = format!("{dir}/stats.json");
        let json = serde_json::to_string_pretty(&table).map_err(|e| e.to_string())?;
        fs::write(&stats_path, json).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[derive(Serialize)]
struct IpcObsMsg {
    tick: u32,
    side: u8,
    obs: Vec<f32>,
}

#[derive(Deserialize)]
struct IpcActMsg {
    #[serde(default)]
    footwork: u8,
    #[serde(default)]
    arm: u8,
    #[serde(default = "default_line")]
    line: u8,
    #[serde(default)]
    wrist_pitch: f64,
    #[serde(default)]
    wrist_yaw: f64,
}

fn default_line() -> u8 {
    1
}

struct IpcProcess {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<Option<String>>,
    faults: u32,
}

impl IpcProcess {
    fn spawn(cmd_str: &str) -> Result<Self, String> {
        let parts: Vec<&str> = cmd_str.split_whitespace().collect();
        if parts.is_empty() {
            return Err("empty IPC command".to_string());
        }
        let mut child = Command::new(parts[0])
            .args(&parts[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to spawn `{cmd_str}`: {e}"))?;

        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout: ChildStdout = child.stdout.take().ok_or("no stdout")?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => {
                        let _ = tx.send(None);
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Some(line.trim().to_string())).is_err() {
                            break;
                        }
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            rx,
            faults: 0,
        })
    }

    fn query(&mut self, msg: &IpcObsMsg, timeout: Duration) -> InputState {
        // Drain any late reply from a previously timed-out tick so responses stay aligned.
        while self.rx.try_recv().is_ok() {}
        let Ok(payload) = serde_json::to_string(msg) else {
            self.faults += 1;
            return InputState::default();
        };
        if writeln!(self.stdin, "{payload}").is_err() || self.stdin.flush().is_err() {
            self.faults += 1;
            return InputState::default();
        }
        match self.rx.recv_timeout(timeout) {
            Ok(Some(line)) => match serde_json::from_str::<IpcActMsg>(&line) {
                Ok(act) => InputState::new(
                    FootworkCmd::from_u8(act.footwork),
                    ArmCmd::from_u8(act.arm),
                    GuardLine::from_u8(act.line),
                    if act.wrist_pitch.is_finite() {
                        act.wrist_pitch
                    } else {
                        0.0
                    },
                    if act.wrist_yaw.is_finite() {
                        act.wrist_yaw
                    } else {
                        0.0
                    },
                ),
                Err(_) => {
                    self.faults += 1;
                    InputState::default()
                }
            },
            _ => {
                self.faults += 1;
                InputState::default()
            }
        }
    }
}

impl Drop for IpcProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn cmd_bot_stdio(bot_name: &str) -> Result<(), String> {
    let mode = parse_bot(bot_name);
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let tick = v.get("tick").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let obs = v
            .get("obs")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
            .unwrap_or_default();
        let dist = obs.first().copied().unwrap_or(0.5) * 7.0;
        let (fw, arm, line_id, pitch, yaw) = match mode {
            SparringMode::IdleDummy => (0u8, 0u8, 1u8, 0.0, 0.0),
            SparringMode::ReactiveGuard => {
                let fw = if dist > 2.3 {
                    if tick % 24 < 6 {
                        1
                    } else {
                        0
                    }
                } else if dist < 1.5 {
                    if tick % 18 < 6 {
                        2
                    } else {
                        0
                    }
                } else {
                    0
                };
                let arm = if dist < 2.0 { 1 } else { 0 };
                (fw, arm, 1, 0.0, 0.0)
            }
            SparringMode::AggressiveLunger => {
                let fw = if dist > 2.1 {
                    if tick % 30 < 12 {
                        1
                    } else {
                        0
                    }
                } else if tick % 45 < 16 {
                    3
                } else {
                    0
                };
                (fw, 1, 0, 0.0, -0.15)
            }
        };
        writeln!(
            stdout,
            "{{\"footwork\":{fw},\"arm\":{arm},\"line\":{line_id},\"wrist_pitch\":{pitch},\"wrist_yaw\":{yaw}}}"
        )
        .map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_ipc_match(
    p1_cmd: &str,
    p2_cmd: &str,
    matches: u32,
    seed: u64,
    score_limit: u8,
    max_ticks: u32,
    timeout_ms: u64,
    out_dir: Option<&str>,
) -> Result<(), String> {
    let mut proc1 = IpcProcess::spawn(p1_cmd)?;
    let mut proc2 = IpcProcess::spawn(p2_cmd)?;
    let timeout = Duration::from_millis(timeout_ms.max(5));

    let mut p1_wins = 0u32;
    let mut p2_wins = 0u32;
    let mut draws = 0u32;
    let mut obs_buf = [0.0_f32; OBS_DIM];

    for m in 0..matches {
        let match_seed = seed + (m as u64);
        let mut state = new_match_state(Weapon::Epee, match_seed);
        state.bout_config = BoutConfig {
            score_limit,
            bout_duration_secs: (max_ticks as f64) / 60.0,
            ..BoutConfig::default()
        };
        state.bout_clock_secs = state.bout_config.bout_duration_secs;
        let mut log = ReplayLog::new(&state);

        let total_budget = max_ticks
            .saturating_add((state.bout_config.priority_duration_secs * 60.0).ceil() as u32 + 120);
        for _ in 0..total_budget {
            if matches!(state.phase, MatchPhase::MatchOver { .. }) {
                break;
            }
            write_ego_observation(&state, 0, &mut obs_buf);
            let i1 = proc1.query(
                &IpcObsMsg {
                    tick: state.tick,
                    side: 0,
                    obs: obs_buf.to_vec(),
                },
                timeout,
            );
            write_ego_observation(&state, 1, &mut obs_buf);
            let i2 = proc2.query(
                &IpcObsMsg {
                    tick: state.tick,
                    side: 1,
                    obs: obs_buf.to_vec(),
                },
                timeout,
            );
            log.record_step(&mut state, i1, i2);
        }

        let winner = state.winner().or_else(|| {
            if state.scores[0] > state.scores[1] {
                Some(0)
            } else if state.scores[1] > state.scores[0] {
                Some(1)
            } else {
                None
            }
        });
        match winner {
            Some(0) => p1_wins += 1,
            Some(1) => p2_wins += 1,
            _ => draws += 1,
        }

        if let Some(dir) = out_dir {
            let path = format!("{dir}/ipc_match_{m}_s{match_seed}.replay.json");
            save_replay(&path, &state, &log).map_err(|e| e.to_string())?;
        }
    }

    println!(
        "IPC Series ({matches} matches): P1 {}W-{}D-{}L | faults: P1={}, P2={}",
        p1_wins, draws, p2_wins, proc1.faults, proc2.faults
    );
    Ok(())
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: sim-cli <match|verify|render|tournament|bot-stdio|ipc-match> [options]");
        eprintln!(
            "  --blade-segments N   elastic blade segments ({MIN_BLADE_SEGMENTS}..={MAX_BLADE_SEGMENTS}, default {DEFAULT_BLADE_SEGMENTS}) for match/tournament/ipc-match"
        );
        std::process::exit(1);
    }

    if let Some(raw) = get_arg(&args, "--blade-segments") {
        match raw.parse::<usize>() {
            Ok(n) if (MIN_BLADE_SEGMENTS..=MAX_BLADE_SEGMENTS).contains(&n) => {
                let _ = BLADE_SEGMENTS_FLAG.set(n);
            }
            _ => {
                eprintln!(
                    "Error: --blade-segments must be an integer in {MIN_BLADE_SEGMENTS}..={MAX_BLADE_SEGMENTS} (got {raw:?})"
                );
                std::process::exit(1);
            }
        }
    }

    let res = match args[1].as_str() {
        "match" => {
            let p1 = get_arg(&args, "--p1").unwrap_or_else(|| "aggressive".to_string());
            let p2 = get_arg(&args, "--p2").unwrap_or_else(|| "reactive".to_string());
            let seed: u64 = get_arg(&args, "--seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(42);
            let score_limit: u8 = get_arg(&args, "--score-limit")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5);
            let max_ticks: u32 = get_arg(&args, "--max-ticks")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3600);
            let out = get_arg(&args, "--out");

            let (st, log) = run_single_rust_match(
                parse_bot(&p1),
                parse_bot(&p2),
                Weapon::Epee,
                seed,
                score_limit,
                max_ticks,
            );
            println!(
                "Match {} vs {} (seed {}, blade_segments {}): {}-{} | ticks={} | hash={:016x}",
                p1,
                p2,
                seed,
                st.blade_segments(),
                st.scores[0],
                st.scores[1],
                st.tick,
                log.final_hash
            );
            if let Some(p) = out {
                save_replay(&p, &st, &log).map_err(|e| e.to_string())
            } else {
                Ok(())
            }
        }
        "verify" => {
            let path =
                get_arg(&args, "--replay").ok_or_else(|| "--replay <path> is required".to_string());
            path.and_then(|p| cmd_verify(&p))
        }
        "render" => {
            let replay =
                get_arg(&args, "--replay").ok_or_else(|| "--replay <path> is required".to_string());
            let out =
                get_arg(&args, "--out").ok_or_else(|| "--out <path.mp4> is required".to_string());
            let p1_name = get_arg(&args, "--p1-name");
            let p2_name = get_arg(&args, "--p2-name");
            let fps: u32 = get_arg(&args, "--fps")
                .and_then(|s| s.parse().ok())
                .unwrap_or(60)
                .clamp(15, 120);
            replay.and_then(|r| {
                out.and_then(|o| cmd_render(&r, &o, p1_name.as_deref(), p2_name.as_deref(), fps))
            })
        }
        "tournament" => {
            let bots_str =
                get_arg(&args, "--bots").unwrap_or_else(|| "idle,reactive,aggressive".to_string());
            let bots: Vec<String> = bots_str.split(',').map(|s| s.trim().to_string()).collect();
            let seeds: u32 = get_arg(&args, "--seeds")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3);
            let score_limit: u8 = get_arg(&args, "--score-limit")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5);
            let max_ticks: u32 = get_arg(&args, "--max-ticks")
                .and_then(|s| s.parse().ok())
                .unwrap_or(2400);
            let out_dir = get_arg(&args, "--out-dir");
            cmd_tournament(&bots, seeds, score_limit, max_ticks, out_dir.as_deref())
        }
        "bot-stdio" => {
            let bot = get_arg(&args, "--bot").unwrap_or_else(|| "reactive".to_string());
            cmd_bot_stdio(&bot)
        }
        "ipc-match" => {
            let p1_cmd =
                get_arg(&args, "--p1-cmd").ok_or_else(|| "--p1-cmd is required".to_string());
            let p2_cmd =
                get_arg(&args, "--p2-cmd").ok_or_else(|| "--p2-cmd is required".to_string());
            let matches: u32 = get_arg(&args, "--matches")
                .and_then(|s| s.parse().ok())
                .unwrap_or(2);
            let seed: u64 = get_arg(&args, "--seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1001);
            let score_limit: u8 = get_arg(&args, "--score-limit")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5);
            let max_ticks: u32 = get_arg(&args, "--max-ticks")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1800);
            let timeout_ms: u64 = get_arg(&args, "--timeout-ms")
                .and_then(|s| s.parse().ok())
                .unwrap_or(100);
            let out_dir = get_arg(&args, "--out-dir");
            p1_cmd.and_then(|c1| {
                p2_cmd.and_then(|c2| {
                    cmd_ipc_match(
                        &c1,
                        &c2,
                        matches,
                        seed,
                        score_limit,
                        max_ticks,
                        timeout_ms,
                        out_dir.as_deref(),
                    )
                })
            })
        }
        other => Err(format!("Unknown subcommand: {other}")),
    };

    if let Err(err) = res {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}
