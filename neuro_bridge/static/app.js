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

  // --- 3D Arena (Three.js with graceful 2D Canvas fallback) ---
  const arenaContainer = document.getElementById("arenaContainer");
  const fallbackCanvas = document.getElementById("fallbackArena");
  let threeScene = null;
  let threeCamera = null;
  let threeRenderer = null;
  let roverGroup = null;
  let focusHalo = null;
  let targetMeshes = [];
  let latestPose = { x: 0, z: 0, yaw_rad: 0, speed: 0 };
  let latestFocus = 0.5;
  let latestTargets = [];

  function initArena() {
    if (window.THREE) {
      try {
        const w = arenaContainer.clientWidth || 520;
        const h = arenaContainer.clientHeight || 270;
        threeScene = new THREE.Scene();
        threeScene.background = new THREE.Color(0xf8fafc);
        threeCamera = new THREE.PerspectiveCamera(50, w / h, 0.1, 100);
        threeCamera.position.set(0, 10, 13);
        threeCamera.lookAt(0, 0, 0);

        threeRenderer = new THREE.WebGLRenderer({ antialias: true });
        threeRenderer.setSize(w, h);
        fallbackCanvas.style.display = "none";
        arenaContainer.appendChild(threeRenderer.domElement);

        const grid = new THREE.GridHelper(40, 20, 0x94a3b8, 0xe2e8f0);
        threeScene.add(grid);

        const light = new THREE.DirectionalLight(0xffffff, 1.1);
        light.position.set(5, 12, 8);
        threeScene.add(light);
        threeScene.add(new THREE.AmbientLight(0x406090, 0.8));

        roverGroup = new THREE.Group();
        const body = new THREE.Mesh(
          new THREE.BoxGeometry(1.1, 0.5, 1.6),
          new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.3, roughness: 0.4 })
        );
        body.position.y = 0.35;
        roverGroup.add(body);

        const nose = new THREE.Mesh(
          new THREE.ConeGeometry(0.4, 0.8, 12),
          new THREE.MeshStandardMaterial({ color: 0x22c55e })
        );
        nose.rotation.x = -Math.PI / 2;
        nose.position.set(0, 0.4, -1.05);
        roverGroup.add(nose);

        focusHalo = new THREE.Mesh(
          new THREE.RingGeometry(1.0, 1.25, 24),
          new THREE.MeshBasicMaterial({ color: 0x22c55e, side: THREE.DoubleSide })
        );
        focusHalo.rotation.x = -Math.PI / 2;
        focusHalo.position.y = 0.05;
        roverGroup.add(focusHalo);

        threeScene.add(roverGroup);

        // 3 interactable target beacons confirmed via Layer 1 triggers
        for (let i = 0; i < 3; i++) {
          const mesh = new THREE.Mesh(
            new THREE.OctahedronGeometry(0.55),
            new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0x451a03 })
          );
          mesh.position.set(0, 0.7, 5 + i * 2);
          threeScene.add(mesh);
          targetMeshes.push(mesh);
        }
      } catch (err) {
        threeRenderer = null;
        fallbackCanvas.style.display = "block";
        logAudio(`<strong>[3D Fallback]</strong> WebGL unavailable, using 2D arena.`);
      }
    }
  }

  function renderArena() {
    if (threeRenderer && roverGroup) {
      roverGroup.position.set(latestPose.x, 0, latestPose.z);
      roverGroup.rotation.y = latestPose.yaw_rad;
      const scale = 0.8 + latestFocus * 0.7;
      focusHalo.scale.set(scale, scale, 1);
      latestTargets.forEach((t, idx) => {
        if (targetMeshes[idx]) {
          targetMeshes[idx].position.set(t.x, 0.75, t.z);
          targetMeshes[idx].rotation.y += 0.03;
        }
      });
      threeCamera.position.x = latestPose.x;
      threeCamera.position.z = latestPose.z + 11;
      threeCamera.lookAt(latestPose.x, 0, latestPose.z);
      threeRenderer.render(threeScene, threeCamera);
    } else {
      const ctx = fallbackCanvas.getContext("2d");
      const w = fallbackCanvas.width;
      const h = fallbackCanvas.height;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#e2e8f0";
      for (let gx = 0; gx < w; gx += 40) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      }
      for (let gy = 0; gy < h; gy += 40) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
      }
      latestTargets.forEach((t) => {
        ctx.fillStyle = "#d97706";
        ctx.beginPath();
        ctx.arc(w / 2 + t.x * 11, h / 2 + t.z * 7, 7, 0, Math.PI * 2);
        ctx.fill();
      });
      const px = w / 2 + latestPose.x * 11;
      const py = h / 2 + latestPose.z * 7;
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(-latestPose.yaw_rad);
      ctx.fillStyle = "#0284c7";
      ctx.beginPath();
      ctx.moveTo(0, -14);
      ctx.lineTo(-10, 10);
      ctx.lineTo(10, 10);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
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
      latestFocus = frame.dsp.focus_score;
      if (frame.world) {
        latestTargets = frame.world.targets || [];
        document.getElementById("targetsConfirmed").textContent = frame.world.confirmed_count || 0;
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
