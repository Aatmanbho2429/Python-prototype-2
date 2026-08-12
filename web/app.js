(function () {
  "use strict";

  const state = {
    queryPath: null,
    folderPath: null,
    lastResults: null,
  };

  const el = (id) => document.getElementById(id);

  function api() {
    if (!window.pywebview || !window.pywebview.api) {
      throw new Error("pywebview API not ready");
    }
    return window.pywebview.api;
  }

  function updateSearchEnabled() {
    el("searchBtn").disabled = !(state.queryPath && state.folderPath);
  }

  // ---- pickers -----------------------------------------------------------
  el("pickImageBtn").addEventListener("click", async () => {
    const res = await api().pick_image();
    if (!res) return;
    state.queryPath = res.path;
    el("queryPath").textContent = res.path;
    const preview = el("queryPreview");
    preview.classList.remove("empty");
    preview.innerHTML = `<img src="${res.thumb}" alt="query" />`;
    updateSearchEnabled();
  });

  el("pickFolderBtn").addEventListener("click", async () => {
    const path = await api().pick_folder();
    if (!path) return;
    state.folderPath = path;
    const folderEl = el("folderPath");
    folderEl.textContent = path;
    folderEl.classList.remove("muted");
    updateSearchEnabled();
  });

  // ---- advanced sliders ----------------------------------------------
  const gaborSlider = el("gaborWeight");
  const gramSlider = el("gramWeight");
  gaborSlider.addEventListener("input", () => {
    el("gaborWeightVal").textContent = parseFloat(gaborSlider.value).toFixed(2);
  });
  gramSlider.addEventListener("input", () => {
    el("gramWeightVal").textContent = parseFloat(gramSlider.value).toFixed(2);
  });

  // ---- progress callbacks (called by Python via evaluate_js) ---------
  window.onIndexProgress = function (i, total) {
    const wrap = el("progressWrap");
    wrap.classList.remove("hidden");
    el("progressLabel").textContent = `Indexing folder — ${i} / ${total}`;
    el("progressBar").style.width = total ? `${(i / total) * 100}%` : "0%";
  };

  window.onVerifyProgress = function (i, total) {
    const wrap = el("progressWrap");
    wrap.classList.remove("hidden");
    el("progressLabel").textContent = `Verifying top candidates (SIFT/RANSAC) — ${i} / ${total}`;
    el("progressBar").style.width = total ? `${(i / total) * 100}%` : "0%";
  };

  // ---- search ----------------------------------------------------------
  el("searchBtn").addEventListener("click", async () => {
    if (!state.queryPath || !state.folderPath) return;
    const btn = el("searchBtn");
    btn.disabled = true;
    btn.textContent = "Searching…";
    el("emptyState").classList.add("hidden");
    el("resultsGrid").innerHTML = "";
    el("resultsSummary").textContent = "";
    el("progressWrap").classList.remove("hidden");
    el("progressLabel").textContent = "Starting…";
    el("progressBar").style.width = "0%";

    const options = {
      topK: parseInt(el("topK").value, 10) || 40,
      verifyAll: el("verifyAllChk").checked,
      recursive: el("recursiveChk").checked,
      gaborWeight: parseFloat(gaborSlider.value),
      gramWeight: parseFloat(gramSlider.value),
      useCache: el("cacheChk").checked,
    };

    try {
      const result = await api().run_search(state.queryPath, state.folderPath, options);
      btn.disabled = false;
      btn.textContent = "Search";
      el("progressWrap").classList.add("hidden");

      if (result.error) {
        el("resultsSummary").textContent = `Error: ${result.error}`;
        el("emptyState").classList.remove("hidden");
        return;
      }
      state.lastResults = result;
      renderResults(result);
      renderPerf(result.timing);
    } catch (e) {
      btn.disabled = false;
      btn.textContent = "Search";
      el("progressWrap").classList.add("hidden");
      el("resultsSummary").textContent = `Error: ${e.message || e}`;
      el("emptyState").classList.remove("hidden");
    }
  });

  function renderResults(result) {
    const grid = el("resultsGrid");
    grid.innerHTML = "";
    el("resultsSummary").innerHTML =
      `<b>${result.count}</b> images scanned &middot; <b>${result.verifiedCount}</b> geometrically verified as embedded`;

    if (!result.results.length) {
      el("emptyState").classList.remove("hidden");
      el("emptyState").querySelector("p").textContent = "No images found in that folder.";
      return;
    }

    result.results.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "result-card";

      const pct = Math.round(item.score * 100);
      let badgeHtml;
      if (item.verified === null || item.verified === undefined) {
        badgeHtml = `<span class="badge pending">not verified</span>`;
      } else if (item.verified.matched) {
        badgeHtml = `<span class="badge embedded">embedded · ${item.verified.inliers} pts</span>`;
      } else {
        badgeHtml = `<span class="badge style-only">style only</span>`;
      }

      card.innerHTML = `
        <img class="result-thumb" src="${item.thumb || ""}" alt="${item.name}" />
        <div class="result-body">
          <div class="result-name" title="${item.path}">${item.name}</div>
          <div class="result-scorerow">
            <span class="score-pill">${pct}%</span>
            ${badgeHtml}
          </div>
        </div>
      `;
      card.addEventListener("click", () => openDetail(result.query, item));
      grid.appendChild(card);
    });
  }

  // ---- performance panel --------------------------------------------------
  function fmtMs(ms) {
    if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
    return Math.round(ms) + " ms";
  }

  function renderPerf(timing) {
    const panel = el("perfPanel");
    if (!timing) {
      panel.classList.add("hidden");
      return;
    }
    panel.classList.remove("hidden");
    el("perfHeadline").textContent = `${fmtMs(timing.wallTotalMs)} total`;

    const maxStage = Math.max(...timing.stages.map((s) => s.ms), 1);
    const stageRows = timing.stages
      .map(
        (s) => `
        <div class="perf-stage-row">
          <div class="perf-stage-name">${s.name}</div>
          <div class="perf-stage-track"><div class="perf-stage-fill" style="width:${(s.ms / maxStage) * 100}%"></div></div>
          <div class="perf-stage-ms">${fmtMs(s.ms)}</div>
        </div>`
      )
      .join("");

    const breakdownRows = timing.breakdown
      .slice(0, 14)
      .map(
        (r) => `
        <tr>
          <td>${r.phase}</td>
          <td class="num">${r.count}</td>
          <td class="num">${fmtMs(r.total_ms)}</td>
          <td class="num">${r.pct}%</td>
          <td class="num">${r.avg_ms.toFixed(2)} ms</td>
          <td class="num">${r.max_ms.toFixed(1)} ms</td>
        </tr>`
      )
      .join("");

    el("perfBody").innerHTML = `
      <div class="perf-stages">${stageRows}</div>
      <table class="perf-table">
        <thead>
          <tr><th>phase</th><th>n</th><th>total</th><th>% of measured</th><th>avg</th><th>max</th></tr>
        </thead>
        <tbody>${breakdownRows}</tbody>
      </table>
      <div class="perf-note">Full report: <code>logs/search_${timing.runId}.json</code> (and a readable copy in <code>logs/app.log</code>)</div>
    `;
  }

  // ---- detail modal ------------------------------------------------------
  const modal = el("detailModal");
  el("modalClose").addEventListener("click", () => modal.classList.add("hidden"));
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.add("hidden");
  });

  let modalCandidatePath = null;
  el("modalOpenFolder").addEventListener("click", () => {
    if (modalCandidatePath) api().open_in_explorer(modalCandidatePath);
  });

  function openDetail(query, item) {
    modalCandidatePath = item.path;
    el("modalQueryImg").src = query.thumb;
    el("modalCandImg").src = item.thumb;
    el("modalCandLabel").textContent = `CANDIDATE — ${item.name}`;

    const v = item.verified;
    const statsEl = el("modalStats");
    let statsHtml = `
      <span>combined score <b>${(item.score * 100).toFixed(1)}%</b></span>
      <span>gabor (orientation) <b>${(item.gaborScore * 100).toFixed(1)}%</b></span>
      <span>gram (texture style) <b>${(item.gramScore * 100).toFixed(1)}%</b></span>
    `;
    if (v && v.matched) {
      statsHtml += `
        <span>geometric match <b style="color:var(--good)">confirmed</b></span>
        <span>inliers <b>${v.inliers} / ${v.good_matches}</b> (${(v.inlier_ratio * 100).toFixed(0)}%)</span>
        <span>scale <b>${v.scale}×</b></span>
      `;
    } else if (v) {
      statsHtml += `<span>geometric match <b style="color:var(--ink-faint)">not confirmed</b> (${v.reason || "insufficient evidence"})</span>`;
    } else {
      statsHtml += `<span style="color:var(--ink-faint)">not in the verified top-K for this search</span>`;
    }
    statsEl.innerHTML = statsHtml;

    modal.classList.remove("hidden");

    // draw the homography box, once the candidate image has its natural size
    const candImg = el("modalCandImg");
    const canvas = el("modalCanvas");
    const draw = () => {
      const ctx = canvas.getContext("2d");
      canvas.width = candImg.clientWidth;
      canvas.height = candImg.clientHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!(v && v.matched && v.box && v.candidate_size)) return;
      const [srcW, srcH] = v.candidate_size;
      const sx = canvas.width / srcW;
      const sy = canvas.height / srcH;
      ctx.strokeStyle = "#c0392b";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      v.box.forEach((pt, i) => {
        const x = pt[0] * sx;
        const y = pt[1] * sy;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.stroke();
    };
    if (candImg.complete) draw();
    else candImg.onload = draw;
    window.addEventListener("resize", draw, { once: true });
  }
})();
