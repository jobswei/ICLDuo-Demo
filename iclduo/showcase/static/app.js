'use strict';

const $ = id => document.getElementById(id);
const STAGES = ['human', 'imagine', 'robot'];
const NAMES = {human: '人类示范', imagine: '大脑想象', robot: '小脑执行'};
const videos = Object.fromEntries(STAGES.map(stage => [stage, $(`${stage}Video`)]));
const state = {library: null, current: null, filter: 'all', mode: 'sequence', playing: false,
  preparing: false, pendingPlay: false, position: 0, durations: {}, errors: new Set(), generation: 0, playToken: 0,
  sound: false, speed: 1, autoTimer: null, raf: null, toastTimer: null,
  polling: false, presenting: false, dialogResume: false};
const posterCache = new Map();

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', `#i-${name}`); svg.append(use); return svg;
}
function node(tag, className, text) {
  const value = document.createElement(tag);
  if (className) value.className = className;
  if (text !== undefined) value.textContent = text;
  return value;
}
function toast(message, error = false) {
  clearTimeout(state.toastTimer);
  $('toast').textContent = message;
  $('toast').classList.toggle('error', error);
  $('toast').hidden = false;
  state.toastTimer = setTimeout(() => {$('toast').hidden = true;}, error ? 6500 : 3500);
}
function timeText(value) {
  if (!Number.isFinite(value)) return '00:00';
  const seconds = Math.max(0, Math.floor(value));
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}
function currentCase() { return state.library?.cases.find(item => item.id === state.current); }
function taskFor(item) { return state.library?.tasks.find(task => task.id === item?.task); }
function filteredCases() { return state.library?.cases.filter(item => state.filter === 'all' || item.task === state.filter) || []; }
function playableStages() { return STAGES.filter(stage => currentCase()?.clips[stage] && state.durations[stage] > 0 && !state.errors.has(stage)); }
function totalDuration() {
  const values = playableStages().map(stage => state.durations[stage]);
  return state.mode === 'sequence' ? values.reduce((a, b) => a + b, 0) : Math.max(0, ...values);
}
function stageAt(position = state.position) {
  const stages = playableStages();
  if (state.mode === 'parallel') return stages.reduce((best, stage) => !best || state.durations[stage] > state.durations[best] ? stage : best, null);
  let offset = 0;
  for (const stage of stages) {
    if (position < offset + state.durations[stage] - .015) return stage;
    offset += state.durations[stage];
  }
  return stages.at(-1) || null;
}
function offsetFor(stage) {
  if (state.mode === 'parallel') return 0;
  let value = 0;
  for (const item of playableStages()) {
    if (item === stage) return value;
    value += state.durations[item];
  }
  return value;
}
function clearAuto() { clearTimeout(state.autoTimer); state.autoTimer = null; }
function pause() {
  clearAuto();
  state.playToken++;
  state.pendingPlay = false;
  state.playing = false; state.preparing = false;
  cancelAnimationFrame(state.raf);
  STAGES.forEach(stage => videos[stage].pause());
  renderTransport();
}
function seekVideos() {
  const active = stageAt();
  for (const stage of playableStages()) {
    const duration = state.durations[stage];
    const target = Math.max(0, Math.min(duration - .015, state.position - offsetFor(stage)));
    if (Math.abs(videos[stage].currentTime - target) > .05) videos[stage].currentTime = target;
    videos[stage].playbackRate = state.speed;
    videos[stage].muted = !state.sound || (state.mode === 'parallel' ? stage !== (playableStages().includes('robot') ? 'robot' : active) : stage !== active);
  }
}
async function waitMetadata(video, generation) {
  if (video.readyState >= 1 && Number.isFinite(video.duration)) return;
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(new Error('视频准备超时')), 15000);
    const loaded = () => finish();
    const failed = () => finish(new Error('视频暂时无法播放'));
    function finish(error) {
      clearTimeout(timer); video.removeEventListener('loadedmetadata', loaded); video.removeEventListener('error', failed);
      error ? reject(error) : resolve();
    }
    video.addEventListener('loadedmetadata', loaded, {once: true});
    video.addEventListener('error', failed, {once: true});
    if (generation !== state.generation) finish();
  });
}
async function play() {
  clearAuto();
  if (!currentCase() || state.preparing) return;
  if (Object.values(currentCase().clips).some(clip => clip.preparing)) {
    state.pendingPlay = true; state.preparing = true; renderTransport(); return;
  }
  const generation = state.generation;
  const token = ++state.playToken;
  state.preparing = true; renderTransport();
  const needed = STAGES.filter(stage => currentCase().clips[stage] && !state.errors.has(stage));
  await Promise.all(needed.map(async stage => {
    try { await waitMetadata(videos[stage], generation); }
    catch (_) { if (generation === state.generation) state.errors.add(stage); }
  }));
  if (generation !== state.generation || token !== state.playToken || !state.preparing) return;
  state.preparing = false;
  if (!playableStages().length) { toast('这组视频暂时无法播放，请选择其他演示。', true); renderTransport(); return; }
  if (state.position >= totalDuration() - .08) state.position = 0;
  state.playing = true;
  seekVideos();
  await playRelevant();
  if (generation !== state.generation || token !== state.playToken || !state.playing) return;
  renderTransport();
  state.raf = requestAnimationFrame(tick);
}
async function playRelevant() {
  const active = stageAt();
  const promises = [];
  for (const stage of playableStages()) {
    const shouldPlay = state.playing && (state.mode === 'parallel' ? state.position < state.durations[stage] - .03 : stage === active);
    if (shouldPlay) promises.push(videos[stage].play().catch(error => {
      if (error.name === 'AbortError') return;
      if (state.playing) { pause(); toast('视频播放已暂停，请点击播放重试。', true); }
    }));
    else videos[stage].pause();
  }
  await Promise.all(promises);
}
function tick() {
  if (!state.playing) return;
  const active = stageAt();
  if (active) state.position = Math.min(totalDuration(), offsetFor(active) + videos[active].currentTime);
  renderTimeline(); renderStages();
  state.raf = requestAnimationFrame(tick);
}
function ended(stage) {
  if (!state.playing) return;
  if (state.mode === 'parallel') {
    if (stage !== stageAt()) return;
    finishCase(); return;
  }
  const stages = playableStages(), index = stages.indexOf(stage);
  if (stage !== stageAt() && Math.abs(state.position - offsetFor(stage) - state.durations[stage]) > .2) return;
  if (index >= 0 && index < stages.length - 1) {
    state.position = offsetFor(stages[index + 1]);
    seekVideos(); playRelevant(); renderTransport();
  } else finishCase();
}
function finishCase() {
  pause(); state.position = totalDuration(); renderTransport();
  if ($('autoAdvance').checked && !document.hidden) {
    $('playbackLabel').textContent = '本组演示结束，即将播放下一组';
    state.autoTimer = setTimeout(() => navigate(1, true), 1300);
  }
}
function renderTimeline() {
  const total = totalDuration();
  $('currentTime').textContent = timeText(state.position);
  $('totalTime').textContent = timeText(total);
  const progress = total > 0 ? Math.min(1000, state.position / total * 1000) : 0;
  $('timeline').value = String(progress);
  $('timeline').style.setProperty('--progress', `${progress / 10}%`);
  $('timeline').disabled = !total || Object.values(currentCase()?.clips || {}).some(clip => clip.preparing);
  $('timeline').setAttribute('aria-valuetext', `${timeText(state.position)} / ${timeText(total)}`);
}
function renderStages() {
  const active = stageAt();
  for (const stage of STAGES) {
    const element = document.querySelector(`.stage[data-stage="${stage}"]`);
    const ready = playableStages().includes(stage);
    const stageActive = ready && (state.mode === 'parallel' ? state.position < state.durations[stage] : active === stage);
    element.classList.toggle('is-active', stageActive && (state.playing || state.position > 0));

  }
}
function renderTransport() {
  const current = currentCase();
  $('playIcon').replaceChildren(icon(state.playing || state.preparing ? 'pause' : 'play').firstChild);
  $('playButton').setAttribute('aria-label', state.playing || state.preparing ? '暂停演示' : '开始演示');
  $('playButton').disabled = !current;
  $('replayButton').disabled = !current;
  $('previousButton').disabled = filteredCases().length < 2;
  $('nextButton').disabled = filteredCases().length < 2;
  const active = stageAt();
  $('playbackLabel').textContent = state.preparing ? '正在准备演示视频…' : state.playing ?
    state.mode === 'parallel' ? '三路视频，正在并行播放' : `正在播放 · ${NAMES[active] || ''}` :
    state.position > 0 ? state.position >= totalDuration() - .08 ? '演示已结束 · 点击重新播放' : '演示已暂停' : '点击播放，开启完整演示';
  $('playbackHint').textContent = state.mode === 'sequence' ? '按顺序观看：人类示范 → 大脑想象 → 小脑执行' : '三路同步起播，保留每段视频的原始节奏';
  renderTimeline(); renderStages();
}
function renderHeading() {
  const item = currentCase(), task = taskFor(item), list = filteredCases();
  $('taskLabel').textContent = task?.english || 'DEMONSTRATION';
  $('caseTitle').textContent = item?.title || '演示内容准备中';
  $('caseOrdinal').textContent = item ? `${String(list.findIndex(value => value.id === item.id) + 1).padStart(2, '0')} / ${String(list.length).padStart(2, '0')}` : '— / —';
  $('caseDescription').textContent = item?.description || '演示内容准备完成后，将自动出现在这里。';
  $('currentTaskName').textContent = task?.title || '演示库';
}
async function poster(url) {
  if (posterCache.has(url)) return posterCache.get(url);
  const promise = (async () => {
    for (let attempt = 0; attempt < 16; attempt++) {
      const response = await fetch(url, {cache: 'default', signal: AbortSignal.timeout(12000)});
      if (response.status === 202) { await new Promise(resolve => setTimeout(resolve, 450)); continue; }
      if (!response.ok) return null;
      return URL.createObjectURL(await response.blob());
    }
    return null;
  })().catch(() => null);
  posterCache.set(url, promise);
  return promise;
}
const posterObserver = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const element = entry.target, url = element.dataset.posterSource;
    posterObserver.unobserve(element);
    poster(url).then(value => { if (value && element.dataset.posterSource === url) element.src = value; });
  }
}, {rootMargin: '350px'});
function attachPoster(element, url, video = false) {
  element.dataset.posterSource = url;
  if (!video) { posterObserver.observe(element); return; }
  poster(url).then(value => {
    if (!value || element.dataset.posterSource !== url) return;
    if (video) element.poster = value;
    else element.src = value;
  });
}
function selectCase(id, {autoplay = false, scroll = false} = {}) {
  const item = state.library?.cases.find(value => value.id === id);
  if (!item) return;
  pause(); state.generation++; state.current = id; state.position = 0;
  state.durations = {}; state.errors.clear();
  const url = new URL(location.href); url.searchParams.set('case', id); history.replaceState(null, '', url);
  for (const stage of STAGES) {
    const video = videos[stage], clip = item.clips[stage];
    const panel = document.querySelector(`.stage[data-stage="${stage}"]`);
    panel.classList.remove('is-error'); panel.classList.toggle('is-loading', !!clip);
    video.pause(); video.removeAttribute('poster'); video.dataset.posterSource = '';
    $(`${stage}Empty`).hidden = !!clip;
    $(`${stage}Empty`).querySelector('strong').textContent = `${NAMES[stage]}${stage === 'robot' ? '实录' : '视频'}即将加入`;
    panel.querySelector('[data-expand]').disabled = !clip;
    if (clip && !clip.preparing && !clip.error) {
      video.dataset.source = clip.url; video.src = clip.url; video.load();
      attachPoster(video, clip.poster, true);
    } else {
      video.dataset.source = ''; video.removeAttribute('src'); video.load();
      if (clip) attachPoster(video, clip.poster, true);
      if (clip?.error) {
        state.errors.add(stage); panel.classList.remove('is-loading'); panel.classList.add('is-error');
        $(`${stage}Empty`).querySelector('strong').textContent = '视频暂时无法播放';
      }
    }
  }
  renderHeading(); renderSelection(); renderTransport();
  if (scroll) $('theater').scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth', block: 'start'});
  if (autoplay) play();
}
function navigate(direction, autoplay = state.playing) {
  const list = filteredCases(); if (!list.length) return;
  const index = list.findIndex(item => item.id === state.current);
  selectCase(list[(index + direction + list.length) % list.length].id, {autoplay});
}
function renderSelection() {
  document.querySelectorAll('.case-card').forEach(card => {
    const selected = card.dataset.id === state.current;
    card.classList.toggle('selected', selected); card.setAttribute('aria-pressed', String(selected));
  });
}
function renderCollection() {
  const filters = $('taskFilters'); filters.replaceChildren();
  const options = [{id: 'all', title: '全部演示', count: state.library?.count || 0}, ...(state.library?.tasks || [])];
  for (const task of options) {
    const button = node('button', 'task-filter', task.title);
    button.classList.toggle('selected', task.id === state.filter);
    button.setAttribute('aria-pressed', String(task.id === state.filter));
    button.append(node('span', 'filter-count', String(task.count)));
    button.addEventListener('click', () => {
      state.filter = task.id; renderCollection();
      if (!filteredCases().some(item => item.id === state.current)) {
        const next = filteredCases().find(item => item.complete) || filteredCases()[0];
        if (next) selectCase(next.id);
      }
      renderHeading();
    });
    filters.append(button);
  }
  const list = filteredCases();
  $('collectionCount').textContent = `${state.library?.count || 0} 组演示 · ${state.library?.tasks.length || 0} 类任务`;
  const grid = $('caseGrid'); grid.replaceChildren();
  list.forEach((item, index) => {
    const button = node('button', 'case-card'); button.dataset.id = item.id;
    button.setAttribute('aria-label', `播放 ${item.title}`);
    const image = node('div', 'case-image'), img = node('img'); img.alt = ''; img.loading = 'lazy';
    const clip = item.clips.human || item.clips.imagine || item.clips.robot;
    if (clip) attachPoster(img, clip.poster);
    const playIcon = node('span', 'case-play'); playIcon.append(icon('play'));
    image.append(img, node('span', 'case-overlay'), node('span', 'case-index', `DEMO ${String(index + 1).padStart(2, '0')}`),
      node('span', 'case-task', taskFor(item)?.english || item.task), playIcon);
    const body = node('div', 'case-card-body'), title = node('div', 'case-card-title');
    title.append(node('h3', '', item.title), icon('arrow'));
    const tags = node('div', 'case-tags'); tags.append(node('span', '', item.tag));
    tags.append(node('span', '', '示范 → 想象 → 执行'));
    tags.append(node('span', item.complete ? 'complete' : '', item.complete ? '完整 Pipeline' : '内容更新中'));
    body.append(title, node('p', '', item.description), tags); button.append(image, body);
    button.addEventListener('click', () => selectCase(item.id, {autoplay: true, scroll: true})); grid.append(button);
  });
  $('noCases').hidden = !!list.length;
  renderSelection();
}
async function refresh({manual = false} = {}) {
  if (state.polling) return;
  state.polling = true;
  try {
    const response = await fetch('/api/library', {cache: 'no-store', signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw new Error('演示库暂时无法连接');
    const library = await response.json(), previous = state.library;
    $('librarySummary').textContent = `${library.count} 组演示 · ${library.complete_count} 组完整 Pipeline`;
    document.querySelector('.library-status').classList.remove('offline');
    if (library.version !== previous?.version) {
      const oldCase = currentCase(); state.library = library;
      if (state.filter !== 'all' && !library.tasks.some(task => task.id === state.filter)) state.filter = 'all';
      const selected = currentCase();
      renderCollection();
      if (!selected) {
        const requested = new URL(location.href).searchParams.get('case');
        const next = library.cases.find(item => item.id === requested) || library.cases.find(item => item.complete) || library.cases[0];
        if (next) selectCase(next.id);
        else { pause(); state.current = null; state.generation++; STAGES.forEach(stage => { videos[stage].removeAttribute('src'); videos[stage].load(); }); }
      } else if (JSON.stringify(selected.clips) !== JSON.stringify(oldCase?.clips)) selectCase(selected.id, {autoplay: state.pendingPlay});
      else renderHeading();
      const empty = !library.count;
      $('emptyLibrary').hidden = !empty;
      for (const selector of ['.theater-top', '.pipeline-labels', '.stage-grid', '.case-switch-row', '.transport', '.timeline-row', '.theater-bottom']) document.querySelector(selector).hidden = empty;
      if (previous && library.count !== previous.count) toast('演示库已更新，新内容已就绪。');
    }
    if (manual) toast('演示库已是最新。');
  } catch (_) {
    $('librarySummary').textContent = '连接暂缓，正在重试';
    document.querySelector('.library-status').classList.add('offline');
    if (manual) toast('暂时无法更新演示库，已有内容仍可查看。', true);
  } finally { state.polling = false; }
}
function setMode(mode) {
  if (state.mode === mode) return;
  const resume = state.playing; pause(); state.mode = mode; state.position = 0; seekVideos();
  for (const [id, name] of [['sequenceMode', 'sequence'], ['parallelMode', 'parallel']]) {
    $(id).classList.toggle('selected', mode === name); $(id).setAttribute('aria-pressed', String(mode === name));
  }
  renderTransport(); if (resume) play();
}
async function presenting(value) {
  state.presenting = value; document.body.classList.toggle('presenting', value);
  $('presentButton').querySelector('span').textContent = value ? '退出演示' : '进入演示';
  $('presentButton').setAttribute('aria-pressed', String(value));
  try {
    if (value && !document.fullscreenElement) await document.documentElement.requestFullscreen();
    else if (!value && document.fullscreenElement) await document.exitFullscreen();
  } catch (_) { /* The in-page presentation layout also works without fullscreen permission. */ }
  if (value) window.scrollTo(0, 0);
}

for (const stage of STAGES) {
  const video = videos[stage], panel = document.querySelector(`.stage[data-stage="${stage}"]`);
  video.addEventListener('loadedmetadata', () => {
    if (!video.dataset.source || !Number.isFinite(video.duration)) return;
    state.durations[stage] = video.duration;
    renderTransport();
  });
  video.addEventListener('loadeddata', () => panel.classList.remove('is-loading'));
  video.addEventListener('ended', () => ended(stage));
  video.addEventListener('error', () => {
    if (!video.dataset.source) return;
    state.errors.add(stage); panel.classList.remove('is-loading'); panel.classList.add('is-error');
    $(`${stage}Empty`).querySelector('strong').textContent = '视频暂时无法播放';
    renderTransport();
  });
}
$('playButton').addEventListener('click', () => state.playing || state.preparing ? pause() : play());
$('replayButton').addEventListener('click', () => { pause(); state.position = 0; seekVideos(); play(); });
$('previousButton').addEventListener('click', () => navigate(-1));
$('nextButton').addEventListener('click', () => navigate(1));
$('sequenceMode').addEventListener('click', () => setMode('sequence'));
$('parallelMode').addEventListener('click', () => setMode('parallel'));
$('refreshButton').addEventListener('click', () => refresh({manual: true}));
$('autoAdvance').addEventListener('change', () => { if (!$('autoAdvance').checked) clearAuto(); });
$('speedSelect').addEventListener('change', () => { state.speed = Number($('speedSelect').value); STAGES.forEach(stage => {videos[stage].playbackRate = state.speed;}); });
$('soundButton').addEventListener('click', () => {
  state.sound = !state.sound;
  $('soundButton').replaceChildren(icon(state.sound ? 'sound' : 'muted'));
  $('soundButton').setAttribute('aria-pressed', String(state.sound));
  $('soundButton').setAttribute('aria-label', state.sound ? '关闭视频原声' : '开启视频原声');
  $('soundButton').title = state.sound ? '关闭视频原声' : '开启视频原声'; seekVideos();
});
$('timeline').addEventListener('input', () => {
  clearAuto(); state.position = totalDuration() * Number($('timeline').value) / 1000;
  seekVideos(); if (state.playing) playRelevant(); renderTransport();
});
$('presentButton').addEventListener('click', () => presenting(!state.presenting));
$('exitPresent').addEventListener('click', () => presenting(false));
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement && state.presenting) presenting(false); });
document.querySelectorAll('[data-expand]').forEach(button => button.addEventListener('click', () => {
  const stage = button.dataset.expand, clip = currentCase()?.clips[stage]; if (!clip) return;
  state.dialogResume = state.playing; pause();
  $('dialogTitle').textContent = `${NAMES[stage]} · ${currentCase().title}`;
  const player = $('dialogVideo'); player.src = clip.url; player.muted = !state.sound; player.playbackRate = state.speed;
  player.currentTime = videos[stage].currentTime;
  $('videoDialog').showModal(); player.play().catch(() => {});
}));
$('closeDialog').addEventListener('click', () => $('videoDialog').close());
$('videoDialog').addEventListener('click', event => { if (event.target === $('videoDialog')) $('videoDialog').close(); });
$('videoDialog').addEventListener('close', () => { $('dialogVideo').pause(); $('dialogVideo').removeAttribute('src'); $('dialogVideo').load(); if (state.dialogResume) play(); });
document.addEventListener('keydown', event => {
  if (event.target.closest('input,select,textarea,button,[contenteditable="true"]') || $('videoDialog').open) return;
  if (event.code === 'Space') { event.preventDefault(); state.playing || state.preparing ? pause() : play(); }
  else if (event.key === 'ArrowRight') { event.preventDefault(); navigate(1); }
  else if (event.key === 'ArrowLeft') { event.preventDefault(); navigate(-1); }
  else if (event.key.toLowerCase() === 'f') presenting(!state.presenting);
  else if (event.key === 'Escape' && state.presenting) presenting(false);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); else refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, 5000);
renderTransport(); refresh();
