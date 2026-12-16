'use strict';
const $ = (id) => document.getElementById(id);
const ui = {status: null, selected: null, demos: [], switching: false, polling: false, editing: false, seedEditing: false, history: null, toastTimer: null};

async function api(url, options = {}, timeout = 8000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(url, {...options, signal: controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
    return data;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('连接超时，请检查服务状态后重试');
    throw error;
  } finally { clearTimeout(timer); }
}

function toast(message, error = false) {
  clearTimeout(ui.toastTimer);
  $('toast').textContent = message;
  $('toast').classList.toggle('error', error);
  $('toast').hidden = false;
  ui.toastTimer = setTimeout(() => {$('toast').hidden = true;}, error ? 9000 : 5000);
}

function basename(path) { return path ? path.split('/').filter(Boolean).pop() : '—'; }
function sizeLabel(size) { return `${(size / 1024 / 1024).toFixed(1)} MB`; }
function timeLabel(timestamp) { return new Date(timestamp * 1000).toLocaleString('zh-CN', {hour12: false}); }
function setText(id, text) { $(id).textContent = text; }

function setVideo(kind, video, emptyTitle, emptyMessage) {
  const player = $(`${kind}Video`), empty = $(`${kind}Empty`), link = $(`${kind}Open`);
  if (player.dataset.source === (video?.url || '')) return;
  player.pause();
  player.dataset.source = video?.url || '';
  if (video) {
    player.src = video.url;
    player.hidden = false;
    empty.hidden = true;
    link.href = video.url;
    link.hidden = false;
  } else {
    player.removeAttribute('src');
    player.hidden = true;
    empty.hidden = false;
    link.hidden = true;
    if (emptyTitle) empty.querySelector('strong').textContent = emptyTitle;
    if (emptyMessage) empty.querySelector('span:last-child').textContent = emptyMessage;
  }
  player.load();
}

function renderSelection() {
  const current = ui.status?.current_demo;
  const active = !!(ui.selected && current && ui.selected.path === current.path);
  $('selectionBadge').textContent = active ? '当前示范' : '待切换';
  $('selectionBadge').classList.toggle('pending', !active);
  $('switchButton').disabled = ui.switching || !ui.status?.online || !$('demoPathInput').value.trim();
  $('switchButton').textContent = ui.switching ? '正在切换…' : current ? '切换 Demo' : '使用此示范';
  for (const id of ['demoPathInput', 'previewButton', 'directoryButton', 'directoryInput']) $(id).disabled = ui.switching;
  $('seedInput').disabled = ui.switching || !ui.status?.online || !ui.status?.supports_set_seed;
  $('seedButton').disabled = $('seedInput').disabled;
}

function selectPreview(video) {
  ui.editing = false;
  ui.selected = video;
  $('demoPathInput').value = video.path;
  setText('demoFilename', video.name);
  $('demoFilename').title = video.path;
  setText('demoVideoInfo', `${sizeLabel(video.size)} · 示范视频`);
  setVideo('demo', video);
  renderSelection(); renderLibrary();
}

function renderLibrary() {
  const query = $('searchInput').value.trim().toLowerCase();
  const list = $('demoList');
  const signature = JSON.stringify([ui.demos.map(v => [v.path, v.size]), query, ui.selected?.path, ui.status?.current_demo?.path, ui.switching]);
  if (list.dataset.signature === signature) return;
  list.dataset.signature = signature;
  const scrollTop = list.scrollTop, scrollLeft = list.scrollLeft;
  list.replaceChildren();
  const filtered = ui.demos.filter((video) => video.name.toLowerCase().includes(query));
  for (const video of filtered) {
    const row = document.createElement('button');
    row.type = 'button'; row.className = 'demo-row'; row.disabled = ui.switching;
    row.classList.toggle('is-selected', video.path === ui.selected?.path);
    row.setAttribute('aria-pressed', String(video.path === ui.selected?.path));
    row.title = video.path;
    const icon = document.createElement('span'); icon.className = 'file-icon'; icon.textContent = '▷'; icon.setAttribute('aria-hidden', 'true');
    const details = document.createElement('span'); details.className = 'file-details';
    const name = document.createElement('strong'); name.textContent = video.name;
    const size = document.createElement('small'); size.textContent = sizeLabel(video.size);
    details.append(name, size); row.append(icon, details);
    if (video.path === ui.status?.current_demo?.path) {
      const active = document.createElement('span'); active.className = 'live-tag'; active.textContent = '使用中'; row.append(active);
    }
    row.addEventListener('click', () => selectPreview(video));
    list.append(row);
  }
  list.scrollTop = scrollTop; list.scrollLeft = scrollLeft;
  $('libraryEmpty').hidden = filtered.length > 0;
  $('libraryEmpty').textContent = query ? '没有匹配的视频。' : '这个目录下没有视频文件。';
  setText('demoCount', `${ui.demos.length} 段`);
}

async function loadDemos(directory) {
  $('directoryButton').disabled = true;
  try {
    const data = await api('/api/demos?' + new URLSearchParams(directory ? {directory} : {}));
    ui.demos = data.videos;
    $('directoryInput').value = data.directory;
    $('directoryInput').title = data.directory;
    renderLibrary();
  } catch (error) { toast(error.message, true); }
  finally { $('directoryButton').disabled = ui.switching; }
}

function showBrain(video, historical = false) {
  ui.history = historical ? video : null;
  const needsDemo = !ui.status?.current_demo;
  setText('brainFilename', video ? video.episode : '等待生成');
  $('brainFilename').title = video?.path || '';
  setVideo('brain', video, needsDemo ? '请选择人类示范' : '等待新一轮生成', needsDemo ? '选择左侧视频或输入完整路径，点击“使用此示范”。' : '客户端发起本轮首次推理后，视频会自动显示在这里。');
  setText('brainVideoInfo', video ? `${historical ? '历史记录 · ' : ''}${video.frames ? `${video.frames} 帧 · ` : ''}${video.fps ? `${video.fps} FPS` : '机器人视频'}` : '等待本轮首次推理');
  setText('outputNotice', historical ? `正在回看 ${video.episode}，对应示范 ${basename(video.human_demo)}。勾选自动跟随可返回当前结果。` : video ? `${video.episode} · 对应示范 ${basename(video.human_demo)} · ${timeLabel(video.modified)}` : needsDemo ? '请先在网页中设置人类示范，再让客户端发起推理。' : '当前 demo 还没有本轮生成结果。客户端发起首次推理后，视频会自动显示。');
}

function renderHistory() {
  const signature = JSON.stringify((ui.status?.videos || []).map(v => [v.path, v.modified, v.human_demo, v.frames, v.fps])) + (ui.history?.path || ui.status?.current_video?.path || '');
  if ($('historyBody').dataset.signature === signature) return;
  $('historyBody').dataset.signature = signature;
  $('historyBody').replaceChildren();
  for (const video of ui.status?.videos || []) {
    const row = document.createElement('tr');
    row.classList.toggle('history-selected', video.path === (ui.history?.path || ui.status?.current_video?.path));
    for (const text of [video.episode, basename(video.human_demo), timeLabel(video.modified), video.frames ? `${video.frames} 帧 / ${video.fps || '—'} FPS` : sizeLabel(video.size)]) {
      const cell = document.createElement('td'); cell.textContent = text; row.append(cell);
    }
    const cell = document.createElement('td'), button = document.createElement('button');
    button.type = 'button'; button.className = 'history-button'; button.textContent = '查看';
    button.setAttribute('aria-label', `查看 ${video.episode}`);
    button.addEventListener('click', () => {$('followLatest').checked = false; showBrain(video, true); renderHistory();});
    cell.append(button); row.append(cell); $('historyBody').append(row);
  }
  $('historyEmpty').hidden = !!ui.status?.videos?.length;
}

function renderStatus(data) {
  const oldDemo = ui.status?.current_demo?.path;
  const followedCurrent = !ui.editing && (!ui.selected || ui.selected.path === oldDemo);
  ui.status = data;
  $('connectionBadge').classList.toggle('is-offline', !data.online);
  setText('connectionText', data.online ? 'Policy 已连接' : 'Policy 未连接');
  setText('policyAddress', `端口 ${data.port}`);
  setText('taskName', data.task);
  setText('brainCheckpoint', data.brain_checkpoint);
  setText('actCheckpoint', data.act_checkpoint);
  setText('brainSteps', `${data.brain_steps} 步去噪`);
  setText('actSteps', `${data.act_steps} 步去噪`);
  setText('videoCount', String(data.video_count));
  setText('currentSeed', data.policy_seed ?? '—');
  if (!ui.seedEditing) $('seedInput').value = data.policy_seed ?? '';
  setText('currentDemoPath', data.current_demo?.path || '尚未配置 demo');
  setText('outputDirectory', data.output_dir || '—');
  setText('updatedAt', `${new Date(data.updated * 1000).toLocaleTimeString('zh-CN', {hour12:false})} 已同步`);
  if (followedCurrent && data.current_demo && data.current_demo.path !== ui.selected?.path && !$('demoPathInput').matches(':focus')) selectPreview(data.current_demo);
  if ($('followLatest').checked) showBrain(data.current_video);
  renderSelection(); renderLibrary(); renderHistory();
}

async function refresh(manual = false) {
  if (ui.polling || ui.switching) return;
  ui.polling = true;
  try { renderStatus(await api('/api/status')); }
  catch (error) {
    $('connectionBadge').classList.add('is-offline'); setText('connectionText', '控制台连接中断');
    if (ui.status) ui.status.online = false;
    renderSelection();
    if (manual || !ui.status) toast(error.message, true);
  } finally { ui.polling = false; }
}

$('directoryForm').addEventListener('submit', event => {event.preventDefault(); loadDemos($('directoryInput').value.trim());});
$('searchInput').addEventListener('input', renderLibrary);
$('demoPathInput').addEventListener('input', () => {ui.editing = true; ui.selected = null; renderSelection();});
$('previewButton').addEventListener('click', async () => {
  const path = $('demoPathInput').value.trim();
  if (!path) return toast('请输入完整的视频路径', true);
  try { selectPreview(await api('/api/video?' + new URLSearchParams({path}))); }
  catch (error) { toast(error.message, true); }
});
$('switchForm').addEventListener('submit', async event => {
  event.preventDefault();
  if (ui.switching || !ui.status?.online) return;
  const path = $('demoPathInput').value.trim();
  if (!path) return;
  ui.switching = true; renderSelection(); renderLibrary();
  try {
    await api('/api/demo', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path})}, 125000);
    $('followLatest').checked = true;
    ui.history = null;
    renderStatus(await api('/api/status'));
    selectPreview(ui.status.current_demo);
    toast('Demo 已切换，启动配置已保存。下一次首次推理将生成新视频。');
  } catch (error) { toast(error.message, true); }
  finally { ui.switching = false; renderSelection(); renderLibrary(); }
});
$('seedInput').addEventListener('input', () => {ui.seedEditing = true;});
$('seedForm').addEventListener('submit', async event => {
  event.preventDefault();
  if (ui.switching || !ui.status?.online || !ui.status?.supports_set_seed) return;
  const seed = Number($('seedInput').value);
  if (!$('seedInput').value.trim() || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
    return toast('Seed 必须是 0 到 4294967295 之间的整数', true);
  }
  ui.switching = true; renderSelection(); renderLibrary();
  try {
    await api('/api/seed', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({seed})}, 125000);
    ui.seedEditing = false;
    ui.history = null;
    $('followLatest').checked = true;
    renderStatus(await api('/api/status'));
    toast(`Policy Seed 已设为 ${seed}，当前 episode 已重置，启动配置已保存。`);
  } catch (error) { toast(error.message, true); }
  finally { ui.switching = false; renderSelection(); renderLibrary(); }
});
$('followLatest').addEventListener('change', () => {if ($('followLatest').checked) {showBrain(ui.status?.current_video); renderHistory();}});
$('refreshButton').addEventListener('click', () => refresh(true));
$('playTogether').addEventListener('click', async () => {
  const players = [$('demoVideo'), $('brainVideo')].filter(video => !video.hidden && video.dataset.source);
  for (const player of players) player.currentTime = 0;
  const results = await Promise.allSettled(players.map(video => video.play()));
  if (results.some(result => result.status === 'rejected')) toast('部分视频未能播放，请使用播放器控件重试', true);
});
$('pauseTogether').addEventListener('click', () => { $('demoVideo').pause(); $('brainVideo').pause(); });
for (const kind of ['demo','brain']) {
  $(`${kind}Video`).addEventListener('loadedmetadata', () => {
    const video = $(`${kind}Video`);
    const context = kind === 'brain' && ui.history ? '历史记录 · ' : '';
    setText(`${kind}VideoInfo`, `${context}${video.duration.toFixed(1)} 秒 · ${video.videoWidth} × ${video.videoHeight}`);
  });
  $(`${kind}Video`).addEventListener('error', () => {
    const video = $(`${kind}Video`);
    if (!video.dataset.source) return;
    const empty = $(`${kind}Empty`);
    video.hidden = true; empty.hidden = false;
    empty.querySelector('strong').textContent = '视频暂时无法播放';
    empty.querySelector('span:last-child').textContent = '可尝试单独打开，或选择 H.264 格式的 MP4 视频。';
  });
}

(async () => {
  await refresh();
  await loadDemos();
  setInterval(() => {if (!document.hidden) refresh();}, 2500);
  document.addEventListener('visibilitychange', () => {if (!document.hidden) refresh();});
})();
