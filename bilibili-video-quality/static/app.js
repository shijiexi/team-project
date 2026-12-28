/* ==========================================================================
   视界诊断 · B站视频内容质量诊断器（前端逻辑，原生 JS，无任何依赖）
   流程：加载 /api/meta → 渲染规则与模型底稿 → 自动用默认关键词诊断一次
   输入 BV 号或关键词按 Enter → /api/search → 渲染单条诊断报告或关键词批量结果
   ========================================================================== */
(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const TIERS = ['优质', '达标', '待优化'];
  const TIER = {
    '优质': { cls: 'high', rank: 2 },
    '达标': { cls: 'mid', rank: 1 },
    '待优化': { cls: 'low', rank: 0 },
  };

  const state = {
    meta: null,
    payload: null,
    query: '',
    filter: '全部',
    sort: 'smart',
    loading: false,
    seq: 0,
    drawerOpen: false,
    lastFocus: null,
    lastError: null,
    preMeta: null,
    preCtx: null,
  };

  /* ------------------------------------------------------------------ 工具 */
  function esc(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function safeUrl(url) {
    const text = String(url || '').trim();
    return /^https?:\/\//i.test(text) ? text : '';
  }

  function fmtInt(value) {
    const n = Number(value || 0);
    if (!isFinite(n)) return '0';
    return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  }

  function fmtCount(value) {
    const n = Number(value || 0);
    if (!isFinite(n)) return '0';
    if (n >= 1e8) {
      const text = (n / 1e8).toFixed(2);
      return text.replace(/\.?0+$/, '') + ' 亿';
    }
    if (n >= 1e4) {
      const text = (n / 1e4).toFixed(1);
      return text.replace(/\.0$/, '') + ' 万';
    }
    return fmtInt(n);
  }

  function fmtPct(value, digits = 1) {
    const n = Number(value || 0);
    if (!isFinite(n)) return '0%';
    return (n * 100).toFixed(digits) + '%';
  }

  function fmtNum(value, digits = 1) {
    const n = Number(value || 0);
    if (!isFinite(n)) return '0';
    return n.toFixed(digits);
  }

  function fmtDuration(seconds) {
    const s = Math.max(0, Math.round(Number(seconds || 0)));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}` : `${m}:${String(sec).padStart(2, '0')}`;
  }

  function shortTime(text) {
    const value = String(text || '').trim();
    const match = value.match(/^\d{4}-(\d{2}-\d{2})(?:\s+(\d{2}:\d{2}))?/);
    return match ? (match[2] ? `${match[1]} ${match[2]}` : match[1]) : value;
  }

  function tierCls(label) {
    return (TIER[label] || {}).cls || 'low';
  }

  function tierRank(label) {
    return TIER[label] ? TIER[label].rank : -1;
  }

  function coverUrl(url, variant) {
    const raw = String(url || '').trim().replace(/^http:\/\//i, 'https://');
    const clean = safeUrl(raw);
    if (!clean) return '';
    if (!/hdslb\.com/i.test(clean) || clean.includes('@')) return clean;
    return clean + (variant === 'report' ? '@960w_540h_1c.webp' : '@480w_270h_1c.webp');
  }

  let toastTimer = null;
  function showToast(message) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = message;
    el.classList.add('show');
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => el.classList.remove('show'), 2600);
  }

  async function fetchJSON(url) {
    let resp;
    try {
      resp = await fetch(url, { headers: { Accept: 'application/json' } });
    } catch (err) {
      throw new Error('连接不上本地服务：请确认运行窗口还开着（双击 start.bat 后不要关闭黑色窗口）。');
    }
    const text = await resp.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch (err) {
      throw new Error(`服务返回了非 JSON 内容（HTTP ${resp.status}），请确认后端已正常启动。`);
    }
    if (!resp.ok || data.ok === false) {
      throw new Error((data && data.error) || `请求失败（HTTP ${resp.status}）`);
    }
    return data;
  }

  /* ---------------------------------------------------------------- 元信息 */
  function populatePrescreen(meta) {
    const pre = meta.prescreen || {};
    state.preMeta = pre;
    const domainSel = $('#preDomain');
    const formSel = $('#preForm');
    if (domainSel) {
      const domains = (pre.domains && pre.domains.length) ? pre.domains : (meta.categories || []);
      domainSel.innerHTML = domains.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join('');
      if (domains.indexOf(meta.default_keyword) >= 0) domainSel.value = meta.default_keyword;
    }
    if (formSel) {
      formSel.innerHTML = '<option value="">自动识别（看标题）</option>' +
        (pre.forms || []).map((f) => `<option value="${esc(f)}">${esc(f)}</option>`).join('');
    }
    if (pre.available === false) {
      const tip = $('#preBtn');
      if (tip) { tip.disabled = true; tip.textContent = '发布前模型未就绪'; }
      const rc = $('#rcBtn');
      if (rc) rc.disabled = true;
      const err = $('#preError');
      if (err) { err.hidden = false; err.textContent = pre.error || '发布前分流模型还没有训练：请运行 python prescreen.py train。'; }
    }
  }

  function renderMeta(meta) {
    populatePrescreen(meta);
    const total = meta.dataset.total;
    $('#snapshotText').textContent = `${fmtInt(total)} 条真实样本`;
    $$('[data-count]').forEach((el) => {
      const label = el.dataset.count;
      if (meta.dataset.class_counts[label] != null) el.textContent = fmtInt(meta.dataset.class_counts[label]);
    });
    const heroTotal = $('#heroTotal');
    if (heroTotal) heroTotal.textContent = fmtInt(total);
    const heroCats = $('#heroCats');
    if (heroCats) heroCats.textContent = String(meta.categories.length);
    const heroAcc = $('#heroAcc');
    if (heroAcc && meta.metrics && meta.metrics.full) {
      heroAcc.textContent = fmtPct(meta.metrics.full.holdout.accuracy, 1);
    }

    // 三档说明直接来自模型指标，避免页面文案与阈值不一致
    const tiers = (meta.metrics && meta.metrics.tiers) || [];
    const tierHint = {
      '优质': '同类前 30%，四项互动率都跑在前面',
      '达标': '同类中间 40%，没有硬伤也不突出',
      '待优化': '同类后 30%，互动效率需要补课',
    };
    tiers.forEach((t) => {
      $$(`[data-tier-desc="${t.label}"]`).forEach((el) => { el.textContent = tierHint[t.label] || t.desc; });
      $$(`[data-tier-short="${t.label}"]`).forEach((el) => { el.textContent = `质量指数 ${t.short}`; });
    });
    const weights = (meta.weights || []).map((w) => `${w.name.replace('率', '')} ${Math.round(w.weight * 100)}%`).join(' · ');
    const heroWeights = $('#heroWeights');
    if (heroWeights && weights) heroWeights.textContent = weights;

    // 快捷 chips：3 个示例视频 + 8 个领域快捷词
    const chips = [];
    (meta.example_bvs || []).forEach((ex) => {
      const cls = tierCls(ex.tag);
      chips.push(
        `<button type="button" class="chip chip-video" data-q="${esc(ex.bvid)}" title="${esc(ex.bvid)} · ${esc(ex.title || '')} · ${fmtCount(ex.play_count)}播放">` +
        `<i class="dot ${cls}" aria-hidden="true"></i>${esc(ex.tag)}示例 <code>${esc(ex.bvid)}</code></button>`
      );
    });
    (meta.categories || []).forEach((cat) => {
      chips.push(`<button type="button" class="chip" data-q="${esc(cat)}"># ${esc(cat)}</button>`);
    });
    $('#quickChips').innerHTML = chips.join('');
  }

  /* ---------------------------------------------------------------- 加载态 */
  function setLoading(on) {
    state.loading = on;
    const loading = $('#resultLoading');
    const content = $('#resultContent');
    const error = $('#resultError');
    const section = $('#resultSection');
    const btn = $('#searchBtn');
    if (on) {
      loading.hidden = false;
      content.hidden = true;
      error.hidden = true;
      section.setAttribute('aria-busy', 'true');
      if (btn) { btn.disabled = true; btn.classList.add('is-loading'); }
    } else {
      loading.hidden = true;
      section.setAttribute('aria-busy', 'false');
      if (btn) { btn.disabled = false; btn.classList.remove('is-loading'); }
    }
  }

  function showError(message, opts = {}) {
    state.payload = null;
    state.lastError = opts;
    const error = $('#resultError');
    const content = $('#resultContent');
    $('#resultLoading').hidden = true;
    content.hidden = true;
    const retry = opts.fatal ? '' :
      `<button type="button" class="primary-btn" data-retry>重试一次</button>`;
    const chips = (state.meta && state.meta.categories ? state.meta.categories : [])
      .map((cat) => `<button type="button" class="ghost-btn" data-q="${esc(cat)}">看「${esc(cat)}」</button>`).join('');
    const hint = opts.fatal
      ? '请先运行 <code>python train.py</code> 训练模型，或重新双击 <code>start.bat</code>。'
      : '检查输入后重试；也可以点下面任意一个领域直接诊断。';
    error.innerHTML =
      `<div class="error-card" role="alert">` +
      `<span class="error-icon" aria-hidden="true">!</span>` +
      `<div class="error-main"><h3>这次没诊断出来</h3><p>${esc(message)}</p><div class="error-actions">${retry}${chips}</div>` +
      `<p class="error-hint">${hint}</p></div></div>`;
    error.hidden = false;
    error.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  function warningBanner(text) {
    if (!text) return '';
    return `<div class="notice-banner" role="status"><span class="notice-icon" aria-hidden="true">!</span><span>${esc(text)}</span></div>`;
  }

  /* ------------------------------------------------------------ 质量指数卡 */
  function qCardHTML(video) {
    const cls = tierCls(video.label);
    const score = Math.max(0, Math.min(100, Number(video.quality_index) || 0));
    const meta = state.meta || {};
    const th = (meta.metrics && meta.metrics.thresholds) || meta.thresholds || { q30: 38.55, q70: 62.69 };
    const q30 = Number(th.q30) || 38.55;
    const q70 = Number(th.q70) || 62.69;
    const next = video.next_grade;
    const gapText = next
      ? `距「${esc(next.target)}」线（质量分 ${fmtNum(next.threshold)}）还差 <b>${fmtNum(next.gap)}</b> 分`
      : '已经站在「优质」线以上（同类前 30%）';
    return (
      `<section class="q-card tier-${cls}" aria-label="质量指数">` +
        `<div class="q-main">` +
          `<span class="q-kicker">质量指数 · 同领域百分位加权</span>` +
          `<div class="q-score"><b>${fmtNum(score)}</b><span>/ 100</span>` +
            `<em class="q-grade ${cls}">${esc(video.index_grade || video.label)}</em></div>` +
          `<p class="q-gap">${gapText}</p>` +
          `<p class="q-verdict">${esc(video.verdict || '')}</p>` +
        `</div>` +
        `<div class="q-scale" role="img" aria-label="质量指数 ${fmtNum(score)}，达标线 ${fmtNum(q30)}，优质线 ${fmtNum(q70)}">` +
          `<div class="q-track">` +
            `<span class="q-zone low" style="width:${q30.toFixed(1)}%"></span>` +
            `<span class="q-zone mid" style="width:${(q70 - q30).toFixed(1)}%"></span>` +
            `<span class="q-zone high" style="width:${(100 - q70).toFixed(1)}%"></span>` +
            `<span class="q-marker" style="left:${score.toFixed(1)}%"><i aria-hidden="true"></i></span>` +
          `</div>` +
          `<div class="q-ticks"><span>0</span><span style="left:${q30.toFixed(1)}%">${fmtNum(q30)} 达标线</span><span style="left:${q70.toFixed(1)}%">${fmtNum(q70)} 优质线</span><span>100</span></div>` +
          `<div class="q-legend"><span><i class="dot low"></i>待优化</span><span><i class="dot mid"></i>达标</span><span><i class="dot high"></i>优质</span></div>` +
        `</div>` +
      `</section>`
    );
  }

  /* ------------------------------------------------------------ 单条报告 HTML */
  function pbarRows(video) {
    return TIERS.map((lab) => {
      const p = Number((video.probs || {})[lab] || 0);
      const active = lab === video.label;
      return (
        `<div class="pbar-row${active ? ' active' : ''}">` +
        `<span class="pbar-label">${lab}</span>` +
        `<span class="pbar-track"><span class="pbar-fill" style="width:${Math.max(p * 100, 1).toFixed(1)}%"></span></span>` +
        `<span class="pbar-val">${fmtPct(p, 1)}</span>` +
        `</div>`
      );
    }).join('');
  }

  function reportHTML(video, payload) {
    const cls = tierCls(video.label);
    const url = safeUrl(video.source_url);
    const cover = coverUrl(video.cover_url, 'report');
    const kpis = [
      ['播放', video.play_count], ['点赞', video.like_count], ['评论', video.reply_count],
      ['收藏', video.favorite_count], ['转发', video.share_count], ['投币', video.coin_count], ['弹幕', video.danmaku_count],
    ].map(([name, value]) => `<div class="kpi"><dt>${name}</dt><dd>${fmtCount(value)}</dd></div>`).join('');

    const metricRows = (video.metrics || []).map((m) => {
      const tag = m.level === 'high' ? '长板' : (m.level === 'low' ? '短板' : '中段');
      return (
        `<div class="metric-row ${m.level}">` +
        `<span class="m-name">${esc(m.name)}</span>` +
        `<span class="m-text">${esc(m.text)}</span>` +
        `<span class="m-track"><span class="m-fill" style="width:${Math.max(3, Number(m.pct) || 0).toFixed(1)}%"></span></span>` +
        `<span class="m-pct">高于 ${Math.round(Number(m.pct) || 0)}% 同类</span>` +
        `<span class="m-tag ${m.level}">${tag}</span>` +
        `</div>`
      );
    }).join('');

    const driverRows = (video.drivers || []).map((d) => {
      const up = d.direction === 'up';
      return (
        `<div class="driver-row">` +
        `<span class="driver-arrow ${up ? 'up' : 'down'}" aria-hidden="true">${up ? '↑' : '↓'}</span>` +
        `<span class="driver-name">${esc(d.name)}</span>` +
        `<span class="driver-value">${esc(d.value_text)}</span>` +
        `<span class="driver-median">同类中位数 ${esc(d.median_text)} · 高于 ${Math.round(Number(d.pct) || 0)}% 同类</span>` +
        `</div>`
      );
    }).join('');

    const strengths = (video.strengths || []).length
      ? video.strengths.map((s) => `<li>${esc(s.text)}</li>`).join('')
      : '<li class="muted">没有单项互动率进入同类前 30%，属于均衡型。</li>';
    const weaknesses = (video.weaknesses || []).length
      ? video.weaknesses.map((w) => `<li>${esc(w.text)}</li>`).join('')
      : '<li class="muted">没有明显短板：各项互动率都高于同类后 30%。</li>';
    const actions = (video.actions || []).map((a) =>
      `<li><span class="advice-tag">${esc(a.metric)}</span><span>${esc(a.text)}</span></li>`
    ).join('');

    const verdictNote = `模型预测「${esc(video.label)}」 · 三分类概率 <b>${fmtPct(video.top_prob, 1)}</b> · ${esc(video.model_used || '')}`;
    const meta = state.meta || {};
    const isDomainModel = !!(video.domain && meta.categories && meta.categories.indexOf(video.domain) >= 0);
    const dimNote = isDomainModel
      ? '模型输入共 16 维（领域模型）：互动规模 2 + 互动效率 6 + 领域 one-hot 8；播放量只做互动率分母，不作为特征。'
      : '模型输入共 8 维（通用模型）：互动规模 2 + 互动效率 6；未知领域不输入领域特征，参考全量 3,200 条。';

    return (
      `<article class="report tier-${cls}">` +
      `<header class="verdict-card">` +
        `<div class="verdict-head">` +
          `<div>` +
            `<span class="verdict-kicker">模型预测质量档位</span>` +
            `<div class="verdict-label">${esc(video.label)}</div>` +
            `<p class="verdict-sub">${verdictNote}</p>` +
          `</div>` +
          `<span class="verdict-badge" aria-hidden="true">${esc(video.label)}</span>` +
        `</div>` +
        `<div class="prob-bars">${pbarRows(video)}</div>` +
        `<p class="verdict-note">三档概率来自互动特征：概率最高的一档即预测标签；质量指数则直接由四项核心互动率的同类百分位算出。</p>` +
      `</header>` +

      qCardHTML(video) +

      `<div class="report-video">` +
        (cover
          ? `<a class="report-cover" href="${esc(url || '#')}" target="_blank" rel="noopener" aria-label="在 B 站打开原视频"><img src="${esc(cover)}" alt="" loading="lazy" decoding="async" referrerpolicy="no-referrer"><span class="cover-play">▶</span></a>`
          : `<span class="report-cover no-cover" aria-hidden="true">无封面</span>`) +
        `<div class="report-info">` +
          `<div class="report-tags">` +
            `<span class="tier-badge ${cls}">${esc(video.label)}</span>` +
            `<span class="model-tag">${esc(video.model_used || '')}</span>` +
            (video.category ? `<span class="cat-tag">${esc(video.category)}</span>` : '') +
          `</div>` +
          `<h2 class="report-title">${esc(video.title || video.bvid)}</h2>` +
          `<p class="report-byline">${esc(video.author || '未知UP主')} · 时长 ${fmtDuration(video.duration_sec)} · 发布 ${esc(video.publish_time || '—')}</p>` +
          `<dl class="kpi-grid">${kpis}</dl>` +
        `</div>` +
      `</div>` +

      `<div class="report-grid">` +
        `<section class="panel">` +
          `<h3>互动率画像 <span>相对参考样本的百分位：≥70% 长板，≤30% 短板</span></h3>` +
          `<div class="metric-list">${metricRows}</div>` +
        `</section>` +
        `<section class="panel">` +
          `<h3>关键特征 <span>按模型重要性，与同类中位数对比</span></h3>` +
          `<div class="driver-list">${driverRows}</div>` +
          `<p class="panel-foot">${dimNote}</p>` +
        `</section>` +
      `</div>` +

      `<section class="panel action-panel">` +
        `<div class="sw-grid">` +
          `<div class="sw-box"><h4><i class="dot high"></i>优势</h4><ul>${strengths}</ul></div>` +
          `<div class="sw-box"><h4><i class="dot low"></i>短板</h4><ul>${weaknesses}</ul></div>` +
        `</div>` +
        `<div class="advice"><h4>下一步可以怎么做</h4><ul>${actions}</ul></div>` +
      `</section>` +

      `<footer class="report-foot">` +
        `<span>模型：${esc(video.model_used || '')} · 参考：${esc((video.reference || (payload && payload.reference) || {}).name || '训练集')}</span>` +
        (url ? `<a href="${esc(url)}" target="_blank" rel="noopener">在 B 站打开原视频 ↗</a>` : '') +
      `</footer>` +
      `</article>`
    );
  }

  /* ------------------------------------------------------------ 单条模式渲染 */
  function renderSingle(payload) {
    const video = payload.videos && payload.videos[0];
    if (!video) { showError('没有拿到视频数据，请重试。', { query: state.query }); return; }
    const def = (state.meta && state.meta.default_keyword) || '美食';
    const content = $('#resultContent');
    content.innerHTML =
      `<div class="result-inner single-mode">` +
        warningBanner(payload.warning || video.warning) +
        reportHTML(video, payload) +
        `<div class="after-actions">` +
          `<button type="button" class="ghost-btn" data-action="refresh">重新抓取最新数据</button>` +
          `<button type="button" class="ghost-btn" data-q="${esc(def)}">看「${esc(def)}」批量诊断</button>` +
          `<span class="after-hint">或在上方输入框换一个 BV 号 / 关键词，按 Enter 重新诊断。</span>` +
        `</div>` +
      `</div>`;
    content.hidden = false;
  }

  /* ------------------------------------------------------------ 关键词模式 */
  function renderKeyword(payload) {
    const s = payload.summary;
    const counts = s.counts || {};
    const shares = s.shares || {};
    const total = s.total || 0;
    const content = $('#resultContent');

    const segments = TIERS.filter((t) => (counts[t] || 0) > 0).map((t) => {
      const width = ((counts[t] || 0) / Math.max(total, 1) * 100).toFixed(2);
      return `<span class="dist-seg ${tierCls(t)}" style="width:${width}%" title="${t} ${counts[t]} 条"></span>`;
    }).join('');

    const legend = TIERS.map((t) =>
      `<span><i class="dot ${tierCls(t)}" aria-hidden="true"></i>${t} <b>${counts[t] || 0}</b> 条 · ${fmtPct(shares[t], 1)}</span>`
    ).join('');

    const topCands = (s.top_candidates || []).map((c, i) =>
      `<button type="button" class="top-cand ${tierCls(c.label)}" data-bvid="${esc(c.bvid)}" aria-label="查看《${esc(c.title)}》的单条诊断报告">` +
        `<span class="top-cand-rank">${i + 1}</span>` +
        `<span class="top-cand-main">` +
          `<span class="top-cand-head"><span class="tier-badge ${tierCls(c.label)}">${esc(c.label)}</span><b>${fmtPct(c.prob, 1)}</b><small>质量分 ${fmtNum(c.quality_index)} · ${fmtCount(c.play_count)}播放</small></span>` +
          `<strong class="top-cand-title">${esc(c.title)}</strong>` +
        `</span>` +
        `<span class="top-cand-arrow" aria-hidden="true">→</span>` +
      `</button>`
    ).join('');

    const tabLabels = ['全部', ...TIERS.filter((t) => (counts[t] || 0) > 0)];
    const tabs = tabLabels.map((t) =>
      `<button type="button" class="filter-tab" role="tab" data-filter="${esc(t)}" aria-selected="${t === state.filter ? 'true' : 'false'}">` +
        `${esc(t)}<span class="tab-count">${t === '全部' ? total : (counts[t] || 0)}</span>` +
      `</button>`
    ).join('');

    const isLive = payload.source === 'bilibili_live';
    const sourceText = isLive ? 'B站实时抓取' : '本地采集快照';
    const fetched = payload.fetched_at ? ` · ${esc(payload.fetched_at)}` : '';
    const refName = (payload.reference && payload.reference.name) || '训练集';

    content.innerHTML =
      `<div class="result-inner keyword-mode">` +
        warningBanner(payload.warning) +
        `<section class="insight-card" aria-label="批量诊断结论">` +
          `<div class="insight-top">` +
            `<span class="insight-kicker">关键词批量诊断 · <b>${esc(payload.query)}</b></span>` +
            `<span class="live-tag"><i class="pulse-dot" aria-hidden="true"></i>${sourceText} · ${total} 条${payload.cached ? ' · 缓存' : ''}</span>` +
          `</div>` +
          `<h2 class="insight-title">「${esc(payload.query)}」里 <em>${fmtPct(shares['优质'], 1)}</em> 是优质，` +
            `达标 ${fmtPct(shares['达标'], 1)} · 待优化 ${fmtPct(shares['待优化'], 1)}</h2>` +
          `<p class="insight-text">${esc(s.insight || '')}</p>` +
          `<div class="dist-bar" role="img" aria-label="优质 ${counts['优质'] || 0} 条，达标 ${counts['达标'] || 0} 条，待优化 ${counts['待优化'] || 0} 条">${segments}</div>` +
          `<div class="dist-legend">${legend}</div>` +
          (topCands
            ? `<div class="top-cands-wrap"><div class="top-cands-label">模型最看好的 ${s.top_candidates.length} 条 <small>点击看完整诊断报告</small></div><div class="top-cands">${topCands}</div></div>`
            : '') +
          `<p class="insight-foot">参考基准：${esc(refName)} · 实时抓取 B 站综合排序前 ${(state.meta && state.meta.live_pages) || 2} 页，过滤播放 &lt; ${(state.meta && state.meta.live_min_play) || 500} 的视频 · 平均质量分 ${fmtNum(s.avg_quality)}${fetched}</p>` +
        `</section>` +
        `<div class="list-toolbar">` +
          `<div class="filter-tabs" role="tablist" aria-label="按诊断档位筛选">${tabs}</div>` +
          `<label class="sort-wrap" for="sortSelect"><span>排序</span>` +
            `<select id="sortSelect">` +
              `<option value="smart">综合推荐</option>` +
              `<option value="quality">质量分最高</option>` +
              `<option value="play">播放量最高</option>` +
              `<option value="like">点赞率最高</option>` +
            `</select>` +
          `</label>` +
        `</div>` +
        `<div class="video-list" id="videoList"></div>` +
      `</div>`;

    const select = $('#sortSelect');
    if (select) select.value = state.sort;
    content.hidden = false;
    renderVideoList();
  }

  function sortedVideos() {
    const payload = state.payload;
    if (!payload || payload.mode !== 'keyword') return [];
    let list = payload.videos.slice();
    if (state.filter !== '全部') list = list.filter((v) => v.label === state.filter);
    const num = (x) => Number(x) || 0;
    const sorters = {
      smart: (a, b) => (tierRank(b.label) - tierRank(a.label)) || (num(b.quality_index) - num(a.quality_index)) || (b.top_prob - a.top_prob) || (b.play_count - a.play_count),
      quality: (a, b) => (num(b.quality_index) - num(a.quality_index)) || (b.top_prob - a.top_prob) || (b.play_count - a.play_count),
      play: (a, b) => b.play_count - a.play_count,
      like: (a, b) => (num((b.rates || {}).like_rate) - num((a.rates || {}).like_rate)) || (b.play_count - a.play_count),
    };
    return list.sort(sorters[state.sort] || sorters.smart);
  }

  function rowHTML(v) {
    const cls = tierCls(v.label);
    const cover = coverUrl(v.cover_url, 'list');
    return (
      `<button type="button" class="video-row ${cls}" data-bvid="${esc(v.bvid)}" aria-label="查看《${esc(v.title)}》的完整诊断报告">` +
        `<span class="row-cover">${cover ? `<img src="${esc(cover)}" alt="" loading="lazy" decoding="async" referrerpolicy="no-referrer">` : ''}</span>` +
        `<span class="row-main">` +
          `<span class="row-tags">` +
            `<span class="tier-badge ${cls}">${esc(v.label)}</span>` +
            `<span class="row-prob">预测概率 <b>${fmtPct(v.top_prob, 1)}</b></span>` +
            `<span class="row-actual">质量分 ${fmtNum(v.quality_index)}</span>` +
          `</span>` +
          `<strong class="row-title">${esc(v.title)}</strong>` +
          `<span class="row-sub">${esc(v.author || '未知UP主')} · ${esc(v.category)} · ${fmtDuration(v.duration_sec)} · ${esc(shortTime(v.publish_time))}</span>` +
          `<span class="row-inline-stats">播放 ${fmtCount(v.play_count)} · 赞 ${fmtCount(v.like_count)} · 藏 ${fmtCount(v.favorite_count)} · 转 ${fmtCount(v.share_count)}</span>` +
        `</span>` +
        `<span class="row-side">` +
          `<span class="row-stat"><b>${fmtCount(v.play_count)}</b>播放</span>` +
          `<span class="row-stat"><b>${fmtCount(v.like_count)}</b>点赞</span>` +
          `<span class="row-stat"><b>${fmtCount(v.favorite_count)}</b>收藏</span>` +
          `<span class="row-stat"><b>${fmtCount(v.share_count)}</b>转发</span>` +
        `</span>` +
        `<span class="row-arrow" aria-hidden="true">→</span>` +
      `</button>`
    );
  }

  function renderVideoList() {
    const listEl = $('#videoList');
    if (!listEl || !state.payload) return;
    const list = sortedVideos();
    if (!list.length) {
      listEl.innerHTML = '<div class="list-empty">这个档位下暂时没有视频，点「全部」看完整列表。</div>';
      return;
    }
    listEl.innerHTML = list.map(rowHTML).join('');
  }

  function renderResult(payload) {
    state.payload = payload;
    state.filter = '全部';
    state.sort = 'smart';
    const error = $('#resultError');
    error.hidden = true;
    if (payload.mode === 'video') renderSingle(payload);
    else renderKeyword(payload);
  }

  /* -------------------------------------------------------------- 抽屉 */
  function findVideo(bvid) {
    if (!state.payload || !state.payload.videos) return null;
    return state.payload.videos.find((v) => v.bvid === bvid) || null;
  }

  function openDrawer(video) {
    if (!video) return;
    const drawer = $('#drawer');
    const backdrop = $('#drawerBackdrop');
    $('#drawerTitle').textContent = `${video.label} · 单条诊断报告`;
    $('#drawerBody').innerHTML = reportHTML(video, state.payload);
    state.drawerOpen = true;
    state.lastFocus = document.activeElement;
    backdrop.hidden = false;
    document.body.classList.add('no-scroll');
    drawer.setAttribute('aria-hidden', 'false');
    window.requestAnimationFrame(() => {
      backdrop.classList.add('show');
      drawer.classList.add('open');
    });
    $('#drawerClose').focus({ preventScroll: true });
  }

  function closeDrawer(immediate = false) {
    if (!state.drawerOpen) return;
    state.drawerOpen = false;
    const drawer = $('#drawer');
    const backdrop = $('#drawerBackdrop');
    drawer.classList.remove('open');
    drawer.setAttribute('aria-hidden', 'true');
    backdrop.classList.remove('show');
    document.body.classList.remove('no-scroll');
    window.setTimeout(() => { if (!state.drawerOpen) backdrop.hidden = true; }, immediate ? 0 : 280);
    if (state.lastFocus && typeof state.lastFocus.focus === 'function') {
      try { state.lastFocus.focus({ preventScroll: true }); } catch (err) { /* ignore */ }
    }
    state.lastFocus = null;
  }

  /* -------------------------------------------------------------- 搜索 */
  async function runSearch(query, opts = {}) {
    const q = String(query || '').trim();
    if (!q) {
      showError('请输入 BV 号或关键词，例如：BV1cgCMzDEoL、美食、健身。', { inputError: true });
      $('#queryInput').focus();
      return;
    }
    const token = ++state.seq;
    state.query = q;
    setLoading(true);
    if (opts.scroll !== false) {
      $('#resultSection').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    try {
      const data = await fetchJSON(`/api/search?q=${encodeURIComponent(q)}${opts.refresh ? '&refresh=1' : ''}`);
      if (token !== state.seq) return;
      renderResult(data);
    } catch (err) {
      if (token !== state.seq) return;
      showError(err.message || '诊断失败，请稍后重试。', { query: q, refresh: !!opts.refresh });
    } finally {
      if (token === state.seq) setLoading(false);
    }
  }

  /* -------------------------------------------------------------- 方法区 */
  function renderMethod(meta) {
    const m = meta.metrics;
    if (!m) return;

    // 留出集指标条
    const strip = [
      {
        tag: '领域模型 · 留出集', value: fmtPct(m.full.holdout.accuracy, 1),
        sub: `Macro-F1 ${fmtPct(m.full.holdout.macro_f1, 1)} · 5 折 CV ${fmtPct(m.full.cv.accuracy, 1)} · 16 维`,
        cls: 'high',
      },
      {
        tag: '通用模型 · 留出集', value: fmtPct(m.generic.holdout.accuracy, 1),
        sub: `Macro-F1 ${fmtPct(m.generic.holdout.macro_f1, 1)} · 5 折 CV ${fmtPct(m.generic.cv.accuracy, 1)} · 8 维`,
        cls: 'mid',
      },
      {
        tag: '跨领域分组验证', value: fmtPct(m.generic.group_cv.accuracy, 1),
        sub: `Macro-F1 ${fmtPct(m.generic.group_cv.macro_f1, 1)} · GroupKFold 4 折 · 每次留出 2 个没见过的领域`,
        cls: 'low',
      },
    ].map((s) =>
      `<div class="stat-card ${s.cls}"><span class="stat-tag">${esc(s.tag)}</span><strong class="stat-value">${esc(s.value)}</strong><span class="stat-sub">${esc(s.sub)}</span></div>`
    ).join('');
    $('#holdoutStrip').innerHTML = strip;

    // 特征分组
    const groups = (meta.feature_groups || []).map((g) =>
      `<div class="feature-group">` +
        `<div class="fg-head"><span class="fg-tag">${esc(g.tag)}</span><b>${esc(g.name)}</b><small>${esc(g.desc)}</small></div>` +
        `<div class="fg-items">${(g.items || []).map((it) => `<span class="fg-chip">${esc(it.name)}</span>`).join('')}</div>` +
      `</div>`
    ).join('');
    $('#featureGroups').innerHTML = groups;

    // 数据覆盖（8 领域堆叠条）
    const byCat = (m.dataset && m.dataset.by_category) || {};
    const legend = `<div class="cov-legend">` +
      TIERS.map((t) => `<span><i class="dot ${tierCls(t)}"></i>${t}</span>`).join('') +
      `<span class="cov-legend-note">每格 = 该领域 400 条里三档的实际占比</span></div>`;
    const covRows = Object.keys(byCat).map((cat) => {
      const item = byCat[cat];
      const total = Math.max(1, item.total);
      const segs = TIERS.map((t) =>
        `<span class="cov-seg ${tierCls(t)}" style="width:${((item.counts[t] || 0) / total * 100).toFixed(1)}%" title="${t} ${item.counts[t] || 0} 条"></span>`
      ).join('');
      return (
        `<div class="cov-row">` +
          `<span class="cov-name">${esc(cat)}</span>` +
          `<span class="cov-track">${segs}</span>` +
          `<span class="cov-num">${item.total} 条</span>` +
        `</div>`
      );
    }).join('');
    $('#coverageBars').innerHTML = legend + `<div class="cov-list">${covRows}</div>`;

    // 候选模型对比表
    const genMap = {};
    (m.generic.cv_table || []).forEach((r) => { genMap[r.name] = r; });
    const cvRows = (m.full.cv_table || []).map((r) => {
      const g = genMap[r.name] || {};
      const fullWin = r.name === m.full.algorithm;
      const genWin = r.name === m.generic.algorithm;
      let verdict = '—';
      if (fullWin && genWin) verdict = '两套均入选';
      else if (fullWin) verdict = '领域模型入选';
      else if (genWin) verdict = '通用模型入选';
      return (
        `<tr class="${fullWin || genWin ? 'row-win' : ''}">` +
          `<td class="cv-name">${esc(r.name)}</td>` +
          `<td class="${fullWin ? 'win' : ''}"><b>${fmtPct(r.accuracy, 1)}</b><small>${fmtPct(r.macro_f1, 1)}</small></td>` +
          `<td class="${genWin ? 'win' : ''}"><b>${fmtPct(g.accuracy, 1)}</b><small>${fmtPct(g.macro_f1, 1)}</small></td>` +
          `<td>${esc(verdict)}</td>` +
        `</tr>`
      );
    }).join('');
    $('#cvTable').innerHTML =
      `<table class="data-table cv-table">` +
        `<thead><tr><th>候选模型</th><th>领域模型 5 折 CV<small>准确率 / Macro-F1</small></th><th>通用模型 5 折 CV<small>准确率 / Macro-F1</small></th><th>结论</th></tr></thead>` +
        `<tbody>${cvRows}</tbody>` +
      `</table>` +
      `<p class="table-note">只在 2,560 条训练集上做 5 折交叉验证（StratifiedKFold，随机种子 42），按 Macro-F1 选最优；留出集 640 条不参与选模。多数类基线为 40.0%（达标 1,280 条）。</p>`;

    // 混淆矩阵
    const holdout = m.full.holdout;
    const order = TIERS;
    const srcLabels = holdout.labels || order.slice().reverse();
    const cm = holdout.confusion || [];
    const maxCell = Math.max(1, ...cm.flat());
    const cmHead = `<tr><th>真实 ＼ 预测</th>${order.map((t) => `<th>${t}</th>`).join('')}<th>召回率</th></tr>`;
    const cmBody = order.map((trueLabel) => {
      const trueIdx = srcLabels.indexOf(trueLabel);
      const row = cm[trueIdx] || [];
      const rowSum = Math.max(1, row.reduce((a, b) => a + Number(b || 0), 0));
      const cells = order.map((predLabel) => {
        const predIdx = srcLabels.indexOf(predLabel);
        const value = Number(row[predIdx] || 0);
        const alpha = 0.06 + 0.5 * (value / maxCell);
        const diag = trueLabel === predLabel ? ' diag' : '';
        return `<td class="cm-cell${diag}" style="background:rgba(30,107,87,${alpha.toFixed(3)})">${value}</td>`;
      }).join('');
      const recall = Number(row[srcLabels.indexOf(trueLabel)] || 0) / rowSum;
      return `<tr><th>${trueLabel}</th>${cells}<td class="cm-recall">${fmtPct(recall, 1)}</td></tr>`;
    }).join('');
    $('#cmTable').innerHTML =
      `<table class="data-table cm-table"><thead>${cmHead}</thead><tbody>${cmBody}</tbody></table>` +
      `<p class="table-note">${esc(m.full.algorithm)}（领域模型）在 640 条留出集上的表现：准确率 ${fmtPct(holdout.accuracy, 1)}，Macro-F1 ${fmtPct(holdout.macro_f1, 1)}；通用模型留出集准确率 ${fmtPct(m.generic.holdout.accuracy, 1)}。</p>`;

    // 特征重要性
    const imp = (m.full.importance || []).slice(0, 10);
    const maxImp = Math.max(0.0001, ...imp.map((r) => Number(r.importance) || 0));
    const impRows = imp.map((r) => {
      const val = Number(r.importance) || 0;
      const width = Math.max(2, Math.max(0, val) / maxImp * 100);
      return (
        `<div class="imp-row">` +
          `<span class="imp-name">${esc(r.name || r.feature)}</span>` +
          `<span class="imp-track"><span class="imp-fill" style="width:${width.toFixed(1)}%"></span></span>` +
          `<span class="imp-val">${val.toFixed(3)}</span>` +
        `</div>`
      );
    }).join('');
    const topGen = (m.generic.importance || []).slice(0, 3)
      .map((r) => `${r.name || r.feature} ${Number(r.importance).toFixed(3)}`).join('、');
    $('#importanceBars').innerHTML =
      `<div class="imp-list">${impRows}</div>` +
      `<p class="table-note">置换重要性：打乱该特征后 Macro-F1 的平均下降。通用模型 Top3：${esc(topGen)}。</p>`;

    // 各领域样本构成表
    const domainRows = (meta.categories || []).map((cat) => {
      const item = byCat[cat];
      if (!item) return '';
      const total = Math.max(1, item.total);
      const segs = TIERS.map((t) =>
        `<span class="cov-seg ${tierCls(t)}" style="width:${((item.counts[t] || 0) / total * 100).toFixed(1)}%"></span>`
      ).join('');
      return (
        `<tr>` +
          `<th>${esc(cat)}</th>` +
          `<td>${item.total}</td>` +
          `<td class="num">${item.counts['优质'] || 0}</td>` +
          `<td class="num">${item.counts['达标'] || 0}</td>` +
          `<td class="num">${item.counts['待优化'] || 0}</td>` +
          `<td class="domain-bar-cell"><span class="cov-track">${segs}</span></td>` +
        `</tr>`
      );
    }).join('');
    $('#domainTable').innerHTML =
      `<table class="data-table domain-table">` +
        `<thead><tr><th>领域</th><th>样本</th><th class="num">优质</th><th class="num">达标</th><th class="num">待优化</th><th>三档占比</th></tr></thead>` +
        `<tbody>${domainRows}</tbody>` +
      `</table>`;
  }


  /* -------------------------------------------------------------- 发布前分流 */
  function probBars(labels, probs, activeLabel) {
    return labels.map((lab) => {
      const p = Number((probs || {})[lab] || 0);
      const active = lab === activeLabel;
      return (
        `<div class="pbar-row${active ? ' active' : ''}">` +
        `<span class="pbar-label">${esc(lab)}</span>` +
        `<span class="pbar-track"><span class="pbar-fill" style="width:${Math.max(p * 100, 1).toFixed(1)}%"></span></span>` +
        `<span class="pbar-val">${fmtPct(p, 1)}</span>` +
        `</div>`
      );
    }).join('');
  }

  function fmtMin(sec) {
    const s = Number(sec || 0);
    return s < 60 ? `${Math.round(s)} 秒` : `${(s / 60).toFixed(1)} 分钟`.replace('.0 分钟', ' 分钟');
  }

  function renderPrescreen(res) {
    state.preCtx = {
      domain: res.domain, title: res.title, duration_min: res.duration_min,
      publish_at: res.publish_at, label: res.label,
    };
    const cls = tierCls(res.label);
    const prof = res.profile || {};
    const d = prof.duration_sec || {};
    const th = (state.meta && state.meta.metrics && state.meta.metrics.thresholds) || { q30: 38.55, q70: 62.69 };
    const marks = { good: ['✓', '良好'], info: ['·', '提示'], warn: ['!', '提醒'] };
    const checklist = (res.checklist || []).map((item) => {
      const m = marks[item.status] || marks.info;
      return (
        `<div class="check-item ${esc(item.status || 'info')}">` +
          `<span class="check-icon" aria-hidden="true">${m[0]}</span>` +
          `<div class="check-main">` +
            `<div class="check-head"><b>${esc(item.name)}</b><span class="check-tag">${m[1]}</span></div>` +
            `<p class="check-text">${esc(item.text)}</p>` +
            (item.advice ? `<p class="check-advice">建议：${esc(item.advice)}</p>` : '') +
          `</div>` +
        `</div>`
      );
    }).join('');
    const goodCount = (res.checklist || []).filter((i) => i.status === 'good').length;
    const warnCount = (res.checklist || []).filter((i) => i.status === 'warn').length;
    const hourList = (prof.peak_hours || []).map((h) => `${String(h).padStart(2, '0')}:00`).join(' / ');

    const box = $('#preResult');
    box.innerHTML =
      `<article class="report tier-${cls} pre-report">` +
        `<header class="verdict-card">` +
          `<div class="verdict-head">` +
            `<div>` +
              `<span class="verdict-kicker">第一段 · 发布前潜力分流（低置信）</span>` +
              `<div class="verdict-label">${esc(res.label)}</div>` +
              `<p class="verdict-sub">《${esc(res.title)}》 · 潜力概率 <b>${fmtPct(res.top_prob, 1)}</b> · ${esc(res.model_used || '')}</p>` +
            `</div>` +
            `<span class="verdict-badge" aria-hidden="true">${esc(res.label)}</span>` +
          `</div>` +
          `<div class="prob-bars">${probBars(['优质', '达标', '待优化'], res.probs, res.label)}</div>` +
          `<p class="verdict-note">${esc((res.confidence || {}).note || '')}</p>` +
        `</header>` +

        `<div class="report-grid">` +
          `<section class="panel">` +
            `<h3>同赛道标杆 <span>「${esc(res.domain)}」400 条样本里的优质画像</span></h3>` +
            `<div class="pre-facts">` +
              `<div class="pre-fact"><span>优质样本常见时长</span><b>${esc(fmtMin(d.p25))} ~ ${esc(fmtMin(d.p75))}</b><small>中位 ${esc(fmtMin(d.median))}</small></div>` +
              `<div class="pre-fact"><span>优质标题常见长度</span><b>中位 ${Math.round(Number((prof.title_len || {}).median || 0))} 字</b><small>你的标题 ${res.title.length} 字</small></div>` +
              `<div class="pre-fact"><span>优质样本高发时段</span><b>${esc(hourList || '—')}</b><small>你的计划 ${esc(res.publish_at || '未定')}</small></div>` +
              `<div class="pre-fact"><span>你的草稿</span><b>${esc(res.duration_min)} 分钟 · ${esc(res.form || '形态未识别')}</b><small>形态来源：${esc(res.form_source || '—')}</small></div>` +
            `</div>` +
            `<p class="panel-foot">三档线沿用正式口径：待优化 &lt; ${fmtNum(th.q30)} ≤ 达标 &lt; ${fmtNum(th.q70)} ≤ 优质（质量指数 0–100）。发布前模型只用得到领域、标题、时长、发布时间与形态，看不到任何互动数据。</p>` +
          `</section>` +
          `<section class="panel">` +
            `<h3>发布前自检清单 <span>良好 ${goodCount} 项 · 提醒 ${warnCount} 项</span></h3>` +
            `<div class="check-list">${checklist}</div>` +
          `</section>` +
        `</div>` +

        `<section class="panel action-panel">` +
          `<div class="advice"><h4>分流建议</h4><p class="pre-advice-text">${esc(res.advice || '')}</p></div>` +
          `<div class="pre-next">` +
            `<span>${esc(res.next_step || '')}</span>` +
            `<button type="button" class="primary-btn" data-action="goto-recheck">去填早期数据复判 ↓</button>` +
          `</div>` +
        `</section>` +
      `</article>`;
    box.hidden = false;
    const rcHint = $('#rcHint');
    if (rcHint) {
      rcHint.textContent = `复判对象：《${res.title}》 · ${res.domain} · ${res.duration_min} 分钟。发布前分流为「${res.label}」，填入发布后早期数据即可对比。`;
    }
    box.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function setPreError(id, message) {
    const el = $(id);
    if (!el) return;
    if (!message) { el.hidden = true; el.textContent = ''; return; }
    el.hidden = false;
    el.textContent = message;
  }

  async function runPrescreen() {
    const domain = ($('#preDomain') || {}).value || '';
    const title = (($('#preTitle') || {}).value || '').trim();
    const duration = (($('#preDuration') || {}).value || '').trim();
    const when = (($('#preWhen') || {}).value || '').trim().replace('T', ' ');
    const form = ($('#preForm') || {}).value || '';
    setPreError('#preError', '');
    if (!title) {
      setPreError('#preError', '请先填写即将发布的视频标题。');
      $('#preTitle').focus();
      return;
    }
    if (!duration || !(Number(duration) > 0)) {
      setPreError('#preError', '请填写时长（分钟，例如 5 或 8.5）。');
      $('#preDuration').focus();
      return;
    }
    const btn = $('#preBtn');
    if (btn) { btn.disabled = true; btn.textContent = '分流中…'; }
    try {
      const qs = new URLSearchParams({ domain, title, duration_min: duration, publish_at: when, form });
      const data = await fetchJSON(`/api/prescreen?${qs.toString()}`);
      renderPrescreen(data);
    } catch (err) {
      setPreError('#preError', err.message || '发布前分流失败，请稍后重试。');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = '发布前分流'; }
    }
  }

  function renderRecheck(payload) {
    const video = payload.videos && payload.videos[0];
    if (!video) { setPreError('#rcError', '没有拿到复判结果，请重试。'); return; }
    const pre = payload.prescreen || {};
    const compare = pre.label
      ? `<div class="pre-compare ${pre.consistent ? 'ok' : 'diff'}" role="status">` +
          `<span class="pre-compare-tag">两段对照</span><span>${esc(pre.note || '')}</span>` +
        `</div>`
      : (pre.note ? `<div class="pre-compare neutral"><span class="pre-compare-tag">复判结果</span><span>${esc(pre.note)}</span></div>` : '');
    const box = $('#rcResult');
    box.innerHTML =
      `<div class="result-inner">` +
        compare +
        warningBanner(payload.warning) +
        reportHTML(video, payload) +
        `<div class="after-actions"><span class="after-hint">权威口径：发布后真实互动数据驱动的正式诊断（领域模型 16 维 / 通用模型 8 维）。想再判一次，改上方数据重新点「回填复判」即可。</span></div>` +
      `</div>`;
    box.hidden = false;
    box.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  async function runRecheck() {
    const ctx = state.preCtx || {};
    const domain = ($('#preDomain') || {}).value || ctx.domain || '';
    const title = (($('#preTitle') || {}).value || '').trim() || ctx.title || '';
    const durationMin = (($('#preDuration') || {}).value || '').trim() || (ctx.duration_min != null ? String(ctx.duration_min) : '');
    const when = (($('#preWhen') || {}).value || '').trim().replace('T', ' ') || ctx.publish_at || '';
    const num = (sel) => {
      const el = $(sel);
      const raw = el ? String(el.value || '').trim() : '';
      return raw === '' ? '' : raw;
    };
    const play = num('#rcPlay');
    setPreError('#rcError', '');
    if (!play || !(Number(play) >= 1)) {
      setPreError('#rcError', '回填复判至少需要填写「播放量」（≥ 1），没有的互动项留空按 0 算。');
      $('#rcPlay').focus();
      return;
    }
    const btn = $('#rcBtn');
    if (btn) { btn.disabled = true; btn.textContent = '复判中…'; }
    try {
      const qs = new URLSearchParams({
        domain, title, duration_sec: String((Number(durationMin) || 0) * 60), publish_at: when,
        play, like: num('#rcLike'), reply: num('#rcReply'), favorite: num('#rcFav'),
        share: num('#rcShare'), coin: num('#rcCoin'), danmaku: num('#rcDanmaku'),
        prescreen_label: ctx.label || '',
      });
      const data = await fetchJSON(`/api/recheck?${qs.toString()}`);
      renderRecheck(data);
    } catch (err) {
      setPreError('#rcError', err.message || '回填复判失败，请稍后重试。');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = '回填复判'; }
    }
  }

  /* -------------------------------------------------------------- 事件 */
  function bindEvents() {
    $('#searchForm').addEventListener('submit', (event) => {
      event.preventDefault();
      runSearch($('#queryInput').value, { scroll: true });
    });

    $('#quickChips').addEventListener('click', (event) => {
      const chip = event.target.closest('[data-q]');
      if (!chip) return;
      $('#queryInput').value = chip.dataset.q;
      runSearch(chip.dataset.q, { scroll: true });
    });

    $('#resultError').addEventListener('click', (event) => {
      const retry = event.target.closest('[data-retry]');
      if (retry) {
        const q = (state.lastError && state.lastError.query) || $('#queryInput').value.trim();
        runSearch(q, { scroll: false, refresh: !!(state.lastError && state.lastError.refresh) });
        return;
      }
      const chip = event.target.closest('[data-q]');
      if (chip) {
        $('#queryInput').value = chip.dataset.q;
        runSearch(chip.dataset.q, { scroll: true });
      }
    });

    $('#resultContent').addEventListener('click', (event) => {
      const chip = event.target.closest('[data-q]');
      if (chip) {
        $('#queryInput').value = chip.dataset.q;
        runSearch(chip.dataset.q, { scroll: true });
        return;
      }
      const action = event.target.closest('[data-action]');
      if (action && action.dataset.action === 'refresh') {
        runSearch(state.query, { scroll: false, refresh: true });
        return;
      }
      const tab = event.target.closest('[data-filter]');
      if (tab) {
        state.filter = tab.dataset.filter;
        $$('.filter-tab', $('#resultContent')).forEach((el) => {
          el.setAttribute('aria-selected', el.dataset.filter === state.filter ? 'true' : 'false');
        });
        renderVideoList();
        return;
      }
      const row = event.target.closest('[data-bvid]');
      if (row) {
        const video = findVideo(row.dataset.bvid);
        if (video) openDrawer(video);
      }
    });

    $('#resultContent').addEventListener('change', (event) => {
      const select = event.target.closest('#sortSelect');
      if (!select) return;
      state.sort = select.value;
      renderVideoList();
    });

    $('#prescreenForm').addEventListener('submit', (event) => {
      event.preventDefault();
      runPrescreen();
    });
    $('#recheckForm').addEventListener('submit', (event) => {
      event.preventDefault();
      runRecheck();
    });
    $('#preResult').addEventListener('click', (event) => {
      const btn = event.target.closest('[data-action="goto-recheck"]');
      if (!btn) return;
      const target = $('#recheckForm');
      if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
      const play = $('#rcPlay');
      if (play) play.focus({ preventScroll: true });
    });

    $('#drawerClose').addEventListener('click', () => closeDrawer());
    $('#drawerBackdrop').addEventListener('click', () => closeDrawer());
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && state.drawerOpen) {
        event.preventDefault();
        closeDrawer();
      }
    });
  }

  async function init() {
    bindEvents();
    try {
      const meta = await fetchJSON('/api/meta');
      state.meta = meta;
      renderMeta(meta);
      renderMethod(meta);
      const def = meta.default_keyword || '美食';
      $('#queryInput').value = def;
      runSearch(def, { scroll: false });
    } catch (err) {
      showError(err.message || '初始化失败：无法读取模型信息。', { fatal: true });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
