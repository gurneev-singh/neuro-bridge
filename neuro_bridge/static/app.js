(() => {
  const CHANNELS = ["Fp1", "Fp2", "Fz", "C3", "Cz", "C4", "T7", "T8"];
  const BUFFER_LEN = 320; // 2.0 seconds @ 160 Hz
  const buffers = CHANNELS.map(() => new Float32Array(BUFFER_LEN));
  const latencyHistory = [];
  let audioEnabled = false;
  let audioCtx = null;

  // --- EEG Oscilloscope Setup ---
  const eegCanvas = document.getElementById("eegCanvas");
  const eegCtx = eegCanvas.getContext("2d");

  function pushSamples(samples8xN) {
    const n = samples8xN[0].length;
    for (let ch = 0; ch < 8; ch++) {
      const buf = buffers[ch];
      buf.copyWithin(0, n);
      for (let i = 0; i < n; i++) {
        buf[BUFFER_LEN - n + i] = samples8xN[ch][i];
      }
    }
  }

  function drawEEG() {
    const w = eegCanvas.width;
    const h = eegCanvas.height;
    eegCtx.fillStyle = "#f8fafc";
    eegCtx.fillRect(0, 0, w, h);

    const rowH = h / 8;
    const colors = ["#0284c7", "#0284c7", "#7c3aed", "#16a34a", "#16a34a", "#16a34a", "#d97706", "#d97706"];

    for (let ch = 0; ch < 8; ch++) {
      const yMid = rowH * (ch + 0.5);
      eegCtx.strokeStyle = "#e2e8f0";
      eegCtx.beginPath();
      eegCtx.moveTo(0, yMid);
      eegCtx.lineTo(w, yMid);
      eegCtx.stroke();

      eegCtx.fillStyle = "#334155";
      eegCtx.font = "12px monospace";
      eegCtx.fillText(CHANNELS[ch], 8, yMid - 8);

      eegCtx.strokeStyle = colors[ch];
      eegCtx.lineWidth = 1.4;
      eegCtx.beginPath();
      const buf = buffers[ch];
      for (let i = 0; i < BUFFER_LEN; i++) {
        const x = 48 + ((w - 56) * i) / (BUFFER_LEN - 1);
        const y = yMid - Math.max(-0.45 * rowH, Math.min(0.45 * rowH, buf[i] * 0.45));
        if (i === 0) eegCtx.moveTo(x, y);
        else eegCtx.lineTo(x, y);
      }
      eegCtx.stroke();
    }
  }

  // --- Smooth 60 FPS Minimalist Perspective Racing Arena ---
  const arenaCanvas = document.getElementById("arenaCanvas");
  const arenaCtx = arenaCanvas.getContext("2d");

  let latestPose = { x: 0, z: 0, yaw_rad: 0, speed: 0 };
  let smoothPose = { x: 0, z: 0, yaw_rad: 0, speed: 0, bank: 0 };
  let latestIntent = "REST";
  let latestFocus = 0.5;
  let latestTargets = [];
  let latestConfirmedCount = 0;
  let trackScroll = 0;
  let confirmPulse = 0;
  const wakeTrail = [];

  function initArena() {
    // High-DPI crisp sizing without external WebGL/CDN failures
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = arenaCanvas.parentElement.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      arenaCanvas.width = Math.round(rect.width * dpr);
      arenaCanvas.height = Math.round(rect.height * dpr);
    }
  }

  function renderArena() {
    const w = arenaCanvas.width;
    const h = arenaCanvas.height;
    const ctx = arenaCtx;

    // 60 FPS butter-smooth interpolation toward latest 40 Hz WebSocket pose
    const prevYaw = smoothPose.yaw_rad;
    smoothPose.x += (latestPose.x - smoothPose.x) * 0.22;
    smoothPose.z += (latestPose.z - smoothPose.z) * 0.22;
    smoothPose.yaw_rad += (latestPose.yaw_rad - smoothPose.yaw_rad) * 0.22;
    smoothPose.speed += (latestPose.speed - smoothPose.speed) * 0.18;
    const targetBank =
      latestIntent === "LEFT" ? -0.26 : latestIntent === "RIGHT" ? 0.26 : (prevYaw - smoothPose.yaw_rad) * 4.0;
    smoothPose.bank += (Math.max(-0.32, Math.min(0.32, targetBank)) - smoothPose.bank) * 0.16;

    trackScroll = (trackScroll + Math.max(0.35, smoothPose.speed * 1.15)) % 40;
    if (confirmPulse > 0) confirmPulse = Math.max(0, confirmPulse - 0.045);

    // 1. Clean Light Horizon & Sky Gradient
    const horizonY = h * 0.34;
    const skyGrad = ctx.createLinearGradient(0, 0, 0, horizonY);
    skyGrad.addColorStop(0, "#f1f5f9");
    skyGrad.addColorStop(1, "#e2e8f0");
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, w, horizonY);

    const gndGrad = ctx.createLinearGradient(0, horizonY, 0, h);
    gndGrad.addColorStop(0, "#e2e8f0");
    gndGrad.addColorStop(1, "#f8fafc");
    ctx.fillStyle = gndGrad;
    ctx.fillRect(0, horizonY, w, h - horizonY);

    // Horizon vanish point shifts smoothly with steering bank for real racing feel
    const vx = w * 0.5 - smoothPose.bank * w * 0.42;
    const roadTopW = w * 0.07;
    const roadBotW = w * 0.78;

    // 2. Minimalist Perspective Track Surface
    ctx.beginPath();
    ctx.moveTo(vx - roadTopW, horizonY);
    ctx.lineTo(vx + roadTopW, horizonY);
    ctx.lineTo(w * 0.5 + roadBotW * 0.5, h);
    ctx.lineTo(w * 0.5 - roadBotW * 0.5, h);
    ctx.closePath();
    const roadGrad = ctx.createLinearGradient(0, horizonY, 0, h);
    roadGrad.addColorStop(0, "#cbd5e1");
    roadGrad.addColorStop(0.35, "#f8fafc");
    roadGrad.addColorStop(1, "#ffffff");
    ctx.fillStyle = roadGrad;
    ctx.fill();

    // Glowing cyan track rails
    ctx.lineWidth = Math.max(2, w * 0.004);
    ctx.strokeStyle = latestIntent === "ARTIFACT_HOLD" ? "#ef4444" : "#0284c7";
    ctx.beginPath();
    ctx.moveTo(vx - roadTopW, horizonY);
    ctx.lineTo(w * 0.5 - roadBotW * 0.5, h);
    ctx.moveTo(vx + roadTopW, horizonY);
    ctx.lineTo(w * 0.5 + roadBotW * 0.5, h);
    ctx.stroke();

    // Perspective scrolling road ribs & center dashes
    for (let i = 0; i < 10; i++) {
      const tRaw = ((i * 40 + trackScroll) % 400) / 400;
      const p = tRaw * tRaw; // Perspective foreshortening
      const y = horizonY + p * (h - horizonY);
      const halfW = roadTopW + p * (roadBotW * 0.5 - roadTopW);
      const cx = vx + p * (w * 0.5 - vx);

      ctx.strokeStyle = `rgba(148, 163, 184, ${0.15 + p * 0.35})`;
      ctx.lineWidth = 1 + p * 1.5;
      ctx.beginPath();
      ctx.moveTo(cx - halfW, y);
      ctx.lineTo(cx + halfW, y);
      ctx.stroke();

      // Dashed center lane marker
      if (i % 2 === 0) {
        const p2 = Math.min(1, ((i * 40 + trackScroll + 16) % 400) / 400);
        const p2Sq = p2 * p2;
        if (p2Sq > p) {
          const y2 = horizonY + p2Sq * (h - horizonY);
          const cx2 = vx + p2Sq * (w * 0.5 - vx);
          ctx.strokeStyle = `rgba(2, 132, 199, ${0.25 + p * 0.55})`;
          ctx.lineWidth = 2 + p * 4;
          ctx.beginPath();
          ctx.moveTo(cx, y);
          ctx.lineTo(cx2, y2);
          ctx.stroke();
        }
      }
    }

    // 3. Project Target Checkpoints relative to rover heading
    const cosY = Math.cos(smoothPose.yaw_rad);
    const sinY = Math.sin(smoothPose.yaw_rad);
    const projectedTargets = [];
    latestTargets.forEach((t) => {
      const dx = t.x - smoothPose.x;
      const dz = t.z - smoothPose.z;
      // Local coordinates: forward is -Z along heading (-sinY, -cosY), right is (+cosY, -sinY)
      const fwd = -(dx * sinY + dz * cosY);
      const right = dx * cosY - dz * sinY;
      // Wrap targets gently into visible track corridor ahead so beacons always look clean
      const depth = ((fwd % 16) + 16) % 16;
      const normDepth = Math.max(0.06, Math.min(0.95, 1.0 - depth / 16));
      projectedTargets.push({ normDepth, laneOffset: Math.max(-0.85, Math.min(0.85, right / 8.0)) });
    });
    projectedTargets.sort((a, b) => a.normDepth - b.normDepth);

    projectedTargets.forEach((pt) => {
      const p = pt.normDepth * pt.normDepth;
      const ty = horizonY + p * (h - horizonY) - p * h * 0.08;
      const roadHalf = roadTopW + p * (roadBotW * 0.5 - roadTopW);
      const cx = vx + p * (w * 0.5 - vx) + pt.laneOffset * roadHalf * 0.72;
      const r = Math.max(4, 5 + p * (w * 0.032));

      // Ground shadow
      ctx.fillStyle = "rgba(217, 119, 6, 0.16)";
      ctx.beginPath();
      ctx.ellipse(cx, ty + r * 1.15, r * 1.1, r * 0.35, 0, 0, Math.PI * 2);
      ctx.fill();

      // Sleek glowing checkpoint diamond/ring
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = Math.max(1.5, 1.5 + p * 2.5);
      ctx.fillStyle = "rgba(245, 158, 11, 0.22)";
      ctx.beginPath();
      ctx.arc(cx, ty, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#d97706";
      ctx.beginPath();
      ctx.arc(cx, ty, r * 0.36, 0, Math.PI * 2);
      ctx.fill();
    });

    // 4. Sleek Minimalist Neural Craft / Rover (bottom center, banking smoothly)
    const craftX = w * 0.5 + smoothPose.bank * w * 0.16;
    const craftY = h * 0.80;
    const craftScale = Math.min(w, h) / 310;

    // Wake trail ribbons
    wakeTrail.push({ x: craftX, y: craftY + 12 * craftScale, bank: smoothPose.bank });
    if (wakeTrail.length > 16) wakeTrail.shift();
    for (let i = 1; i < wakeTrail.length; i++) {
      const prev = wakeTrail[i - 1];
      const cur = wakeTrail[i];
      const age = i / wakeTrail.length;
      const drop = (wakeTrail.length - i) * 3.5 * craftScale;
      ctx.strokeStyle = `rgba(2, 132, 199, ${age * 0.35})`;
      ctx.lineWidth = 3 * age * craftScale;
      ctx.beginPath();
      ctx.moveTo(prev.x - 14 * craftScale, prev.y + drop);
      ctx.lineTo(cur.x - 14 * craftScale, cur.y + drop * 0.7);
      ctx.moveTo(prev.x + 14 * craftScale, prev.y + drop);
      ctx.lineTo(cur.x + 14 * craftScale, cur.y + drop * 0.7);
      ctx.stroke();
    }

    // Confirm shockwave ring on Layer-1 DOUBLE_BLINK / JAW_TAP
    if (confirmPulse > 0) {
      const ringR = (1.0 - confirmPulse) * 95 * craftScale + 24 * craftScale;
      ctx.strokeStyle = `rgba(22, 163, 74, ${confirmPulse})`;
      ctx.lineWidth = 3.5 * craftScale;
      ctx.beginPath();
      ctx.ellipse(craftX, craftY + 6 * craftScale, ringR, ringR * 0.42, 0, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.save();
    ctx.translate(craftX, craftY);
    ctx.rotate(smoothPose.bank);
    ctx.scale(craftScale, craftScale);

    // Focus aura ring under craft
    const auraR = 26 + latestFocus * 16;
    ctx.strokeStyle = latestIntent === "ARTIFACT_HOLD" ? "rgba(220, 38, 38, 0.55)" : "rgba(22, 163, 74, 0.45)";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.ellipse(0, 14, auraR, auraR * 0.36, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Soft drop shadow
    ctx.fillStyle = "rgba(15, 23, 42, 0.14)";
    ctx.beginPath();
    ctx.ellipse(0, 15, 24, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // Sleek minimal delta-wing rover body
    const hullGrad = ctx.createLinearGradient(0, -24, 0, 14);
    hullGrad.addColorStop(0, "#38bdf8");
    hullGrad.addColorStop(1, "#0284c7");
    ctx.fillStyle = hullGrad;
    ctx.beginPath();
    ctx.moveTo(0, -26);
    ctx.lineTo(24, 10);
    ctx.lineTo(8, 6);
    ctx.lineTo(0, 12);
    ctx.lineTo(-8, 6);
    ctx.lineTo(-24, 10);
    ctx.closePath();
    ctx.fill();

    // Crisp canopy highlight
    ctx.fillStyle = "#e0f2fe";
    ctx.beginPath();
    ctx.moveTo(0, -16);
    ctx.lineTo(7, 2);
    ctx.lineTo(0, -1);
    ctx.lineTo(-7, 2);
    ctx.closePath();
    ctx.fill();

    // Rear thruster glow
    ctx.fillStyle = latestIntent === "ARTIFACT_HOLD" ? "#ef4444" : "#22c55e";
    ctx.beginPath();
    ctx.arc(0, 10, 4.5 + smoothPose.speed * 0.9, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();

    // 5. Minimal Corner Telemetry Overlay inside Arena
    ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
    ctx.font = `600 ${Math.round(11 * craftScale)}px Inter, system-ui, sans-serif`;
    ctx.fillText(`STEER: ${latestIntent}   •   SPEED: ${smoothPose.speed.toFixed(1)} m/s`, 14, 22 * craftScale);
    if (latestIntent === "ARTIFACT_HOLD") {
      ctx.fillStyle = "#dc2626";
      ctx.fillText("SAFETY BRAKE ENGAGED", w - 165 * craftScale, 22 * craftScale);
    }
  }

  // --- Tier 1 & Tier 2 Bone-Conduction Web Audio ---
  function logAudio(msg) {
    const box = document.getElementById("audioLog");
    const item = document.createElement("div");
    item.className = "log-entry";
    item.innerHTML = msg;
    box.prepend(item);
    while (box.children.length > 25) box.removeChild(box.lastChild);
  }

  function playTier1Earcon(cue) {
    if (!audioEnabled || !audioCtx) return;
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    const panner = audioCtx.createStereoPanner();

    osc.type = cue.cue === "ARTIFACT_HOLD" ? "sawtooth" : "sine";
    osc.frequency.setValueAtTime(cue.freq_hz || 440, now);
    panner.pan.setValueAtTime(cue.pan || 0, now);

    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.14, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);

    osc.connect(gain).connect(panner).connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.15);
    logAudio(`<strong>[Tier-1 &lt;15ms]</strong> Earcon ${cue.cue} (pan ${cue.pan}, ${cue.freq_hz} Hz)`);
  }

  function speakTier2Voice(voice) {
    logAudio(`<strong>[Tier-2 AI Co-Pilot]</strong> ${voice.text}`);
    if (!audioEnabled || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(voice.text);
    utt.rate = 1.05;
    utt.onstart = () => postJson("/api/audio_state", { active: true });
    utt.onend = () => postJson("/api/audio_state", { active: false });
    utt.onerror = () => postJson("/api/audio_state", { active: false });
    window.speechSynthesis.speak(utt);
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return res.json();
  }

  // --- Controls Wiring ---
  document.querySelectorAll("[data-decoder]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll("[data-decoder]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      await postJson("/api/control", { decoder_mode: btn.dataset.decoder });
    });
  });

  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll("[data-source]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const subj = Number(btn.dataset.subj || 4);
      const out = await postJson("/api/control", { source_mode: btn.dataset.source, subject_id: subj });
      if (!out.ok) logAudio(`<strong>[Source Error]</strong> ${out.error}`);
    });
  });

  document.getElementById("injectDoubleBlinkBtn").addEventListener("click", () => {
    postJson("/api/control", { inject_event: "double_blink" });
  });
  document.getElementById("injectJawTapBtn").addEventListener("click", () => {
    postJson("/api/control", { inject_event: "jaw_tap" });
  });
  document.getElementById("startCalibrateBtn").addEventListener("click", async () => {
    const out = await postJson("/api/calibrate/start", {});
    if (out.ok) logAudio("<strong>[Calibration]</strong> Guided 18s recording started...");
  });

  document.querySelectorAll("[data-intent]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll("[data-intent]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      await postJson("/api/control", { forced_intent: btn.dataset.intent });
    });
  });

  const artMap = {
    artBlink: "blink_burst",
    artEmg: "jaw_emg",
    art60hz: "powerline_60hz",
    artMotion: "motion_drift",
  };
  Object.entries(artMap).forEach(([elId, field]) => {
    document.getElementById(elId).addEventListener("change", (e) => {
      postJson("/api/control", { [field]: e.target.checked });
    });
  });

  document.getElementById("enableAudioBtn").addEventListener("click", () => {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    audioEnabled = !audioEnabled;
    document.getElementById("enableAudioBtn").textContent = audioEnabled
      ? "Spatial Audio Enabled"
      : "Enable Spatial Audio & Voice";
    logAudio(audioEnabled ? "<strong>[Audio Ready]</strong> Bone-conduction cues active." : "Audio muted.");
  });

  document.getElementById("triggerCopilotBtn").addEventListener("click", async () => {
    const out = await postJson("/api/copilot", {});
    if (out.tier2_voice) speakTier2Voice(out.tier2_voice);
  });

  // --- WebSocket Live Loop ---
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/stream`);

    ws.onmessage = (ev) => {
      const frame = JSON.parse(ev.data);
      pushSamples(frame.samples_uv);

      document.getElementById("sourceName").textContent = frame.source;
      document.getElementById("latencyMs").textContent = `${frame.latency_ms.toFixed(2)} ms`;
      latencyHistory.push(frame.latency_ms);
      if (latencyHistory.length > 200) latencyHistory.shift();
      const sorted = [...latencyHistory].sort((a, b) => a - b);
      const p99 = sorted[Math.floor(sorted.length * 0.99)] || frame.latency_ms;
      document.getElementById("latencyP99").textContent = `${p99.toFixed(2)} ms`;

      const guardPill = document.getElementById("audioGuardPill");
      const guardState = document.getElementById("audioGuardState");
      if (frame.dsp.audio_guard_active) {
        guardPill.classList.add("guard-on");
        guardState.textContent = "ECHO GUARD ON";
      } else {
        guardPill.classList.remove("guard-on");
        guardState.textContent = "IDLE";
      }

      const artBadge = document.getElementById("artifactBadge");
      if (frame.dsp.artifact_detected) {
        artBadge.classList.add("warn");
        artBadge.textContent = `VETO: ${frame.dsp.artifact_reason}`;
      } else {
        artBadge.classList.remove("warn");
        artBadge.textContent = "SIGNAL CLEAN";
      }

      document.getElementById("bandTheta").textContent = frame.dsp.band_powers.theta;
      document.getElementById("bandAlpha").textContent = frame.dsp.band_powers.alpha;
      document.getElementById("bandBeta").textContent = frame.dsp.band_powers.beta;
      document.getElementById("emgRms").textContent = `${frame.dsp.emg_rms_uv} uV`;

      const intentPill = document.getElementById("intentState");
      intentPill.textContent = frame.intent.state;
      intentPill.className = "intent-pill";
      if (frame.intent.state === "ARTIFACT_HOLD") intentPill.classList.add("hold");
      else if (frame.intent.state !== "REST") intentPill.classList.add("active");

      const p = frame.intent.probabilities;
      const setBar = (barId, txtId, val) => {
        const pct = Math.round(val * 100);
        document.getElementById(barId).style.width = `${pct}%`;
        document.getElementById(txtId).textContent = `${pct}%`;
      };
      setBar("probLeftBar", "probLeftTxt", p.LEFT || 0);
      setBar("probRightBar", "probRightTxt", p.RIGHT || 0);
      setBar("probFwdBar", "probFwdTxt", p.FORWARD || 0);
      setBar("focusBar", "focusTxt", frame.dsp.focus_score || 0);

      document.getElementById("gtLabel").textContent = frame.ground_truth;
      latestPose = frame.pose;
      latestIntent = frame.intent.state;
      latestFocus = frame.dsp.focus_score;
      if (frame.world) {
        latestTargets = frame.world.targets || [];
        const newConfirmed = frame.world.confirmed_count || 0;
        if (newConfirmed > latestConfirmedCount) {
          confirmPulse = 1.0;
        }
        latestConfirmedCount = newConfirmed;
        document.getElementById("targetsConfirmed").textContent = newConfirmed;
      }

      if (frame.calibration) {
        const cal = frame.calibration;
        document.getElementById("calStatusText").textContent = cal.message;
        const banner = document.getElementById("calBanner");
        if (cal.active) {
          banner.classList.remove("hidden");
          document.getElementById("calCueText").textContent = `CALIBRATING (${cal.trial_index}/${cal.total_trials}): IMAGINE ${cal.current_cue}`;
          document.getElementById("calProgressBar").style.width = `${Math.round(cal.progress * 100)}%`;
        } else {
          banner.classList.add("hidden");
        }
      }

      document.getElementById("layer2Focus").textContent = `${Math.round((frame.dsp.focus_score || 0) * 100)}%`;
      document.getElementById("layer2Load").textContent = `${Math.round((frame.dsp.cognitive_load || 0) * 100)}%`;
      document.getElementById("layer3State").textContent = frame.intent.state;

      const l1 = document.getElementById("layer1Badge");
      if (frame.dsp.gesture_trigger) {
        l1.textContent = `${frame.dsp.gesture_trigger} -> CONFIRM`;
        logAudio(`<strong>[Layer-1 Trigger]</strong> ${frame.dsp.gesture_trigger} -> 3D Target Confirmed!`);
      } else if (frame.dsp.artifact_detected) {
        l1.textContent = `VETO: ${frame.dsp.artifact_reason}`;
      } else {
        l1.textContent = "READY (CLEAN)";
      }
      if (frame.audio.tier1_cue) playTier1Earcon(frame.audio.tier1_cue);
      if (frame.audio.tier2_voice) speakTier2Voice(frame.audio.tier2_voice);
    };

    ws.onclose = () => setTimeout(connectWS, 1500);
  }

  function animate() {
    drawEEG();
    renderArena();
    requestAnimationFrame(animate);
  }

  async function syncInitialStatus() {
    try {
      const st = await (await fetch("/api/status")).json();
      document.querySelectorAll("[data-decoder]").forEach((b) => {
        b.classList.toggle("active", b.dataset.decoder === st.decoder_mode);
      });
      document.querySelectorAll("[data-source]").forEach((b) => {
        const isPhys = st.source.startsWith("physionet");
        if (!isPhys && b.dataset.source === "synthetic") b.classList.add("active");
        else if (isPhys && b.dataset.source === "physionet" && st.source.endsWith(String(b.dataset.subj).padStart(3, "0"))) b.classList.add("active");
        else b.classList.remove("active");
      });
    } catch (_) {}
  }

  initArena();
  syncInitialStatus();
  connectWS();
  animate();
})();
