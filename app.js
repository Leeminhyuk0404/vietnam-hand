// VietSign PWA - camera recognition + gamified daily practice.
// TensorFlow/MediaPipe assets are loaded from pinned public CDNs; camera frames stay on-device.

const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32';
const TF = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const DICTIONARY_URL = 'https://www.tudienngonngukyhieu.com/';
const TF_MODEL_KEY = 'indexeddb://vietsign-gamified-model-v1';
const DATA_DB = 'vietsign-local-data-v1';
const STATE_KEY = 'vietsign-progress-v1';
const DATA_KEY = 'gesture-samples';
const DURATION = 1500, STEPS = 20, MAX_GAP = 150;
const DETECT_INTERVAL = 1000 / 30 - 2;
const MAX_MISSING_RATIO = 0.2;
const STABLE_CONFIDENCE = 0.74;
const $ = id => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');

const defaultState = () => ({
  totalXP: 0,
  dailyGoal: 20,
  streak: 0,
  bestStreak: 0,
  lastStreakDate: null,
  dailyXP: {},
  lessonsCompleted: 0,
  favorites: [],
  history: [],
  searchHistory: [],
  names: ['xin chào', 'cảm ơn'],
  target: 10,
  modelReady: false,
  trainedCounts: null
});

let appState = defaultState();
let data = [[], []];
let names = ['xin chào', 'cảm ơn'];
let target = 10;
let detector, tf, stream, model;
let loading = false, training = false, predicting = false;
let capture = null, ring = [], raf = 0;
let lastVideo = -1, lastDetect = 0, lastPredict = 0;
let trackingSamples = [], lastStats = 0;
let predictionWindow = [];
let lastStableLabel = null, lastLoggedLabel = null, lastLoggedAt = 0;
let lastPredictedLabel = null;
let deferredInstallPrompt = null;
let activeScreen = 'learn';
let lessonActive = false, lessonQuestion = 0, lessonCorrect = 0, lessonTarget = 0;
let lessonHearts = 3, lessonAnswered = false, lessonXPStart = 0, lastLessonEvalAt = 0, lessonLastAttemptLabel = null;
let toastTimer = 0;

// ---------- Storage ----------
function readAppState() {
  try {
    const stored = JSON.parse(localStorage.getItem(STATE_KEY) || 'null');
    if (stored && typeof stored === 'object') appState = { ...defaultState(), ...stored };
  } catch { appState = defaultState(); }
  if (!Array.isArray(appState.favorites)) appState.favorites = [];
  if (!Array.isArray(appState.history)) appState.history = [];
  if (!Array.isArray(appState.searchHistory)) appState.searchHistory = [];
  if (!Array.isArray(appState.names) || appState.names.length !== 2) appState.names = ['xin chào', 'cảm ơn'];
  if (!Array.isArray(appState.trainedCounts) && appState.trainedCounts !== null) appState.trainedCounts = null;
  names = appState.names.slice(0, 2);
  target = Number.isInteger(appState.target) ? appState.target : 10;
  if (appState.lastStreakDate && appState.lastStreakDate !== dateKey() && appState.lastStreakDate !== yesterdayKey()) appState.streak = 0;
}
function saveAppState() {
  appState.names = names.slice();
  appState.target = target;
  try { localStorage.setItem(STATE_KEY, JSON.stringify(appState)); }
  catch { showToast('저장 공간이 부족해 일부 기록을 저장하지 못했어요.'); }
}
let dbPromise;
function openDataDB() {
  if (!('indexedDB' in window)) return Promise.reject(new Error('IndexedDB를 사용할 수 없습니다.'));
  if (!dbPromise) dbPromise = new Promise((resolve, reject) => {
    const request = indexedDB.open(DATA_DB, 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains('app')) db.createObjectStore('app');
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('로컬 데이터 저장소를 열 수 없습니다.'));
  });
  return dbPromise;
}
async function dbGet(key) {
  const db = await openDataDB();
  return new Promise((resolve, reject) => {
    const request = db.transaction('app', 'readonly').objectStore('app').get(key);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}
async function dbSet(key, value) {
  const db = await openDataDB();
  return new Promise((resolve, reject) => {
    const request = db.transaction('app', 'readwrite').objectStore('app').put(value, key);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}
async function dbDelete(key) {
  const db = await openDataDB();
  return new Promise((resolve, reject) => {
    const request = db.transaction('app', 'readwrite').objectStore('app').delete(key);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}
async function loadSamples() {
  try {
    const stored = await dbGet(DATA_KEY);
    if (stored && Array.isArray(stored.data) && stored.data.length === 2) {
      data = stored.data;
      if (Array.isArray(stored.names) && stored.names.length === 2) names = stored.names;
      if (Number.isInteger(stored.target)) target = stored.target;
      appState.names = names.slice();
      appState.target = target;
      saveAppState();
    }
  } catch {
    // App can still be used for short-lived camera tests if storage is blocked.
  }
}
async function saveSamples() {
  try {
    await dbSet(DATA_KEY, { data, names, target, updatedAt: Date.now() });
    return true;
  } catch {
    showToast('브라우저 저장소에 접근할 수 없어 수집 데이터가 새로고침 후 사라질 수 있어요.');
    return false;
  }
}

// ---------- Dates, XP, streaks ----------
function dateKey(date = new Date()) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}
function yesterdayKey() {
  const date = new Date();
  date.setDate(date.getDate() - 1);
  return dateKey(date);
}
function todayXP() { return Number(appState.dailyXP[dateKey()] || 0); }
function levelInfo() {
  const xp = Math.max(0, Number(appState.totalXP || 0));
  const level = Math.floor(xp / 100) + 1;
  const current = xp % 100;
  const titles = ['새싹', '손짓 수련생', '표현 탐험가', '소통 연습가', '수화 도전자', '수화 메이트'];
  return { level, current, title: titles[Math.min(level - 1, titles.length - 1)] };
}
function addXP(points, reason = '학습 보상') {
  const amount = Math.max(0, Math.round(points));
  if (!amount) return;
  const today = dateKey();
  const before = Number(appState.dailyXP[today] || 0);
  appState.dailyXP[today] = before + amount;
  appState.totalXP += amount;
  let streakUpdated = false;
  if (appState.dailyXP[today] >= appState.dailyGoal && appState.lastStreakDate !== today) {
    appState.streak = appState.lastStreakDate === yesterdayKey() ? Math.max(1, appState.streak + 1) : 1;
    appState.bestStreak = Math.max(appState.bestStreak, appState.streak);
    appState.lastStreakDate = today;
    streakUpdated = true;
  }
  const keys = Object.keys(appState.dailyXP).sort();
  for (const key of keys.slice(0, Math.max(0, keys.length - 40))) delete appState.dailyXP[key];
  saveAppState();
  renderDashboard();
  if (streakUpdated) showToast(`🔥 ${appState.streak}일 연속 학습 달성! 오늘도 해냈어요.`);
  else showToast(`+${amount} XP · ${reason}`);
}
function formatTime(timestamp) {
  return new Intl.DateTimeFormat('ko-KR', { hour: '2-digit', minute: '2-digit' }).format(new Date(timestamp));
}
function renderWeek() {
  const root = $('weekStrip');
  root.replaceChildren();
  const today = new Date();
  const labels = ['일', '월', '화', '수', '목', '금', '토'];
  const start = new Date(today);
  start.setDate(today.getDate() - 6);
  for (let i = 0; i < 7; i++) {
    const date = new Date(start);
    date.setDate(start.getDate() + i);
    const key = dateKey(date);
    const cell = document.createElement('div');
    cell.className = `day-cell${Number(appState.dailyXP[key] || 0) >= appState.dailyGoal ? ' done' : ''}${key === dateKey() ? ' today' : ''}`;
    const circle = document.createElement('b');
    circle.textContent = Number(appState.dailyXP[key] || 0) >= appState.dailyGoal ? '✓' : String(date.getDate());
    const label = document.createElement('span');
    label.textContent = labels[date.getDay()];
    cell.append(circle, label);
    root.append(cell);
  }
}
function renderDashboard() {
  const today = dateKey();
  if (Number(appState.dailyXP[today] || 0) >= Number(appState.dailyGoal || 20) && appState.lastStreakDate !== today) {
    appState.streak = appState.lastStreakDate === yesterdayKey() ? Math.max(1, appState.streak + 1) : 1;
    appState.bestStreak = Math.max(appState.bestStreak || 0, appState.streak);
    appState.lastStreakDate = today;
    saveAppState();
  }
  const level = levelInfo();
  const xp = todayXP();
  const goal = Number(appState.dailyGoal || 20);
  const percent = Math.min(100, Math.round(xp / goal * 100));
  $('topStreak').textContent = appState.streak || 0;
  $('topXP').textContent = appState.totalXP || 0;
  $('dailyXPText').textContent = `${xp} / ${goal} XP`;
  $('dailyProgressBar').style.width = `${percent}%`;
  $('dailyEncouragement').textContent = percent >= 100 ? '오늘 목표를 달성했어요! 내일도 이어가 봐요 🎉' : xp > 0 ? `잘하고 있어요! 목표까지 ${Math.max(0, goal - xp)} XP 남았어요.` : '오늘의 목표까지 조금씩 도전해 봐요!';
  $('homeLevel').textContent = `Lv. ${level.level}`;
  $('homeLessons').textContent = `${appState.lessonsCompleted || 0}회`;
  $('homeFavorites').textContent = `${appState.favorites.length}개`;
  $('profileLevel').textContent = `레벨 ${level.level} · ${level.title}`;
  $('profileXP').textContent = `총 ${appState.totalXP || 0} XP를 모았어요.`;
  $('levelProgressText').textContent = `${level.current} / 100 XP`;
  $('levelProgressBar').style.width = `${level.current}%`;
  $('profileStreak').textContent = `${appState.streak || 0}일`;
  $('profileBestStreak').textContent = `${appState.bestStreak || 0}일`;
  $('profileLessons').textContent = `${appState.lessonsCompleted || 0}회`;
  $('favoriteCount').textContent = `${appState.favorites.length}개`;
  renderWeek();
  renderFavorites();
  renderHistory();
  updateHomeGestures();
}

// ---------- Favorites and history ----------
function isFavorite(label) { return appState.favorites.includes(label); }
function toggleFavorite(label) {
  const value = String(label || '').trim();
  if (!value) return;
  if (isFavorite(value)) {
    appState.favorites = appState.favorites.filter(item => item !== value);
    showToast('즐겨찾기에서 삭제했어요.');
  } else {
    appState.favorites = [value, ...appState.favorites].slice(0, 50);
    showToast('⭐ 즐겨찾기에 저장했어요.');
  }
  saveAppState();
  renderDashboard();
  updateFavoriteButton();
}
function updateFavoriteButton() {
  const button = $('favoritePrediction');
  if (!button) return;
  const active = lastPredictedLabel && isFavorite(lastPredictedLabel);
  button.textContent = active ? '★ 즐겨찾기 저장됨' : '☆ 즐겨찾기';
}
function addRecognitionHistory(label, confidence) {
  const now = Date.now();
  if (lastLoggedLabel === label && now - lastLoggedAt < 4000) return;
  lastLoggedLabel = label;
  lastLoggedAt = now;
  appState.history.unshift({ label, confidence: Math.round(confidence * 100), at: now });
  appState.history = appState.history.slice(0, 30);
  saveAppState();
  renderHistory();
}
function renderFavorites() {
  const root = $('favoriteList');
  if (!root) return;
  root.replaceChildren();
  if (!appState.favorites.length) {
    const empty = document.createElement('p'); empty.className = 'muted-copy'; empty.textContent = '아직 즐겨찾기한 수화가 없어요.'; root.append(empty); return;
  }
  for (const label of appState.favorites) {
    const row = document.createElement('div'); row.className = 'saved-row';
    const symbol = document.createElement('span'); symbol.className = 'saved-symbol'; symbol.textContent = '⭐';
    const main = document.createElement('div'); main.className = 'saved-main';
    const title = document.createElement('strong'); title.textContent = label;
    const sub = document.createElement('small'); sub.textContent = '즐겨찾기 표현';
    main.append(title, sub);
    const search = document.createElement('button'); search.textContent = '사전 보기'; search.addEventListener('click', () => searchDictionary(label));
    const remove = document.createElement('button'); remove.textContent = '삭제'; remove.addEventListener('click', () => toggleFavorite(label));
    row.append(symbol, main, search, remove); root.append(row);
  }
}
function renderHistory() {
  const root = $('recognitionHistory');
  if (!root) return;
  root.replaceChildren();
  if (!appState.history.length) {
    const empty = document.createElement('p'); empty.className = 'muted-copy'; empty.textContent = '아직 인식 기록이 없어요.'; root.append(empty); return;
  }
  for (const item of appState.history.slice(0, 15)) {
    const row = document.createElement('div'); row.className = 'saved-row';
    const symbol = document.createElement('span'); symbol.className = 'saved-symbol'; symbol.textContent = '✋';
    const main = document.createElement('div'); main.className = 'saved-main';
    const title = document.createElement('strong'); title.textContent = item.label;
    const sub = document.createElement('small'); sub.textContent = `${formatTime(item.at)} · 안정 인식 ${item.confidence}%`;
    main.append(title, sub);
    const search = document.createElement('button'); search.textContent = '사전 보기'; search.addEventListener('click', () => searchDictionary(item.label));
    row.append(symbol, main, search); root.append(row);
  }
}
function updateHomeGestures() {
  for (let i = 0; i < 2; i++) {
    $(`homeName${i}`).textContent = names[i];
    const star = document.querySelector(`[data-favorite-index="${i}"]`);
    if (star) {
      star.textContent = isFavorite(names[i]) ? '★' : '☆';
      star.setAttribute('aria-label', `${names[i]} ${isFavorite(names[i]) ? '즐겨찾기 해제' : '즐겨찾기'}`);
    }
  }
  const trained = Boolean(appState.modelReady);
  const samplesReady = data.every(items => items.length >= target);
  $('lessonAvailability').textContent = trained ? '준비 완료! 카메라로 5문제에 도전해 보세요.' : samplesReady ? '데이터 수집 완료 · 모델을 학습하면 연습할 수 있어요.' : '먼저 동작 두 개를 등록하고 모델을 학습해 주세요.';
  $('startLesson').textContent = trained ? '오늘의 미션 시작 →' : '수화 등록하러 가기 →';
}

// ---------- Screen navigation ----------
function selectScreen(screen) {
  if (screen !== 'camera' && lessonActive) { lessonActive = false; $('lessonPrompt').hidden = true; }
  if (screen !== 'camera' && stream) stopCamera();
  activeScreen = screen;
  document.querySelectorAll('[data-screen]').forEach(section => {
    const selected = section.dataset.screen === screen;
    section.hidden = !selected;
    section.classList.toggle('active', selected);
  });
  document.querySelectorAll('.nav-item').forEach(button => {
    const selected = button.dataset.go === screen;
    button.classList.toggle('active', selected);
    if (selected) button.setAttribute('aria-current', 'page'); else button.removeAttribute('aria-current');
  });
  if (screen === 'profile') renderDashboard();
  if (screen === 'camera') controls();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
document.querySelectorAll('[data-go]').forEach(button => button.addEventListener('click', event => {
  event.preventDefault();
  selectScreen(button.dataset.go);
}));
document.querySelectorAll('[data-favorite-index]').forEach(button => button.addEventListener('click', () => {
  const index = Number(button.dataset.favoriteIndex);
  toggleFavorite(names[index]);
}));
document.querySelectorAll('[data-daily-goal]').forEach(button => button.addEventListener('click', () => {
  appState.dailyGoal = Number(button.dataset.dailyGoal);
  saveAppState();
  document.querySelectorAll('[data-daily-goal]').forEach(item => item.classList.toggle('selected', item === button));
  renderDashboard();
  showToast(`하루 목표를 ${appState.dailyGoal} XP로 바꿨어요.`);
}));

// ---------- Dictionary ----------
function renderSearchHistory() {
  const root = $('searchHistory');
  root.replaceChildren();
  if (!appState.searchHistory.length) {
    const empty = document.createElement('span'); empty.className = 'muted-copy'; empty.textContent = '아직 검색 기록이 없습니다.'; root.append(empty); return;
  }
  for (const term of appState.searchHistory) {
    const chip = document.createElement('button'); chip.type = 'button'; chip.className = 'history-chip'; chip.textContent = term;
    chip.addEventListener('click', () => searchDictionary(term)); root.append(chip);
  }
}
function searchDictionary(rawTerm) {
  const term = String(rawTerm || '').trim();
  if (!term) { showToast('검색할 베트남어 단어를 입력해 주세요.'); return; }
  $('dictionaryQuery').value = term;
  appState.searchHistory = [term, ...appState.searchHistory.filter(item => item.toLocaleLowerCase() !== term.toLocaleLowerCase())].slice(0, 8);
  saveAppState(); renderSearchHistory();
  const url = `${DICTIONARY_URL}?s=${encodeURIComponent(term)}`;
  $('dictionaryFrame').src = url;
  $('dictionaryExternal').href = url;
  selectScreen('dictionary');
}
$('dictionaryForm').addEventListener('submit', event => { event.preventDefault(); searchDictionary($('dictionaryQuery').value); });

// ---------- Camera and model ----------
const trackingInfo = $('trackingInfo');
function resetTrackingStats() { trackingSamples = []; lastStats = 0; }
function updateTrackingStats(now, found) {
  trackingSamples.push({ t: now, found });
  while (trackingSamples.length && trackingSamples[0].t < now - 1000) trackingSamples.shift();
  if (now - lastStats < 500) return;
  lastStats = now;
  const count = trackingSamples.length;
  const span = count > 1 ? now - trackingSamples[0].t : 0;
  const fps = span ? (count - 1) * 1000 / span : 0;
  const rate = Math.round(trackingSamples.filter(sample => sample.found).length / count * 100);
  trackingInfo.textContent = `분석 ${fps.toFixed(1)} FPS · 손 검출 ${rate}% · 한 손 추적`;
}
function expiredCapture(now) {
  if (!capture || now < capture.start) return false;
  const last = capture.frames.at(-1)?.t ?? capture.start;
  return now - last > MAX_GAP;
}
function showToast(message) {
  const node = $('toast');
  node.textContent = message;
  node.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove('show'), 2300);
}
function say(message) {
  if (activeScreen === 'camera') $('training').textContent = message;
}
function modelSummary() {
  if (!appState.modelReady) return '아직 학습한 모델이 없습니다.';
  const counts = (appState.trainedCounts || data.map(items => items.length)).map((count, index) => `${names[index]} ${count}회`).join(' · ');
  const pending = data.some((items, index) => items.length !== (appState.trainedCounts || data.map(list => list.length))[index]);
  return `현재 모델: ${counts}로 학습${pending ? ' · 추가 데이터는 재학습 후 반영됩니다.' : ''}`;
}
function controls() {
  const busy = loading || training || Boolean(capture);
  $('start').disabled = busy || Boolean(stream);
  $('stop').disabled = !stream || training;
  for (let c = 0; c < 2; c++) {
    $(`record${c}`).disabled = busy || !stream || lessonActive;
    $(`count${c}`).textContent = data[c].length;
    $(`goal${c}`).textContent = target;
    $(`name${c}`).disabled = busy || lessonActive;
    $(`label${c}`).textContent = names[c];
    $(`record${c}`).setAttribute('aria-label', `${names[c]} 1회 기록`);
  }
  $('train').disabled = busy || lessonActive || data.some(items => items.length < target);
  $('target').disabled = busy || lessonActive;
  for (const n of [5, 10, 20]) $(`goal${n}`).disabled = busy || lessonActive;
  $('collectTab').disabled = busy || lessonActive;
  $('predictTab').disabled = busy || lessonActive;
  $('lookupPrediction').disabled = !lastPredictedLabel;
  $('favoritePrediction').disabled = !lastPredictedLabel;
  $('modelInfo').textContent = $('trainedCounts').textContent = modelSummary();
  $('reset').disabled = busy || lessonActive || (!appState.modelReady && !data[0].length && !data[1].length);
  $('predict').disabled = busy || !model || !stream || lessonActive;
  $('predict').textContent = predicting ? '실시간 인식 중지' : '실시간 인식 시작';
  $('trainHelp').textContent = `각 동작 ${target}회 이상 모으면 학습할 수 있어요. 현재 ${data[0].length}회 / ${data[1].length}회 수집.`;
  updateHomeGestures();
}
function clearPrediction(text = '모델 학습 후 동작을 보여 주세요.') {
  $('prediction').textContent = text;
  $('cameraPrediction').hidden = true;
  lastPredictedLabel = null;
  lastStableLabel = null;
  predictionWindow = [];
  $('lookupPrediction').disabled = true;
  $('favoritePrediction').disabled = true;
  for (let c = 0; c < 2; c++) { $(`p${c}`).textContent = '—'; $(`m${c}`).value = 0; }
}
function loadTF() {
  return new Promise((resolve, reject) => {
    if (window.tf) return resolve(window.tf);
    const script = document.createElement('script');
    script.src = TF; script.crossOrigin = 'anonymous';
    script.onload = () => window.tf ? resolve(window.tf) : reject(new Error('TensorFlow.js를 불러오지 못했습니다.'));
    script.onerror = () => { script.remove(); reject(new Error('TensorFlow.js 다운로드에 실패했습니다. 네트워크를 확인해 주세요.')); };
    document.head.append(script);
  });
}
async function initialize() {
  if (detector && tf) return;
  const [vision, tensorflow] = await Promise.all([import(`${MP}/vision_bundle.mjs`), loadTF()]);
  tf = tensorflow;
  try { await tf.setBackend('webgl'); await tf.ready(); }
  catch { await tf.setBackend('cpu'); await tf.ready(); }
  const files = await vision.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const options = { baseOptions: { modelAssetPath: HAND_MODEL, delegate: 'GPU' }, runningMode: 'VIDEO', numHands: 1, minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.6, minTrackingConfidence: 0.6 };
  try { detector = await vision.HandLandmarker.createFromOptions(files, options); }
  catch { options.baseOptions.delegate = 'CPU'; detector = await vision.HandLandmarker.createFromOptions(files, options); }
  if (!model && appState.modelReady) {
    try {
      model = await tf.loadLayersModel(TF_MODEL_KEY);
      model.compile({ optimizer: tf.train.adam(0.003), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
      $('training').textContent = '저장된 학습 모델을 불러왔어요.';
    } catch {
      model = null;
      appState.modelReady = false;
      appState.trainedCounts = null;
      saveAppState();
      showToast('저장된 모델을 찾지 못했어요. 다시 학습해 주세요.');
    }
  }
}
async function startCamera() {
  loading = true; controls(); $('cue').textContent = '카메라와 손 인식 모델을 준비하고 있어요…';
  try {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) throw new Error('카메라 사용은 HTTPS 주소에서 Safari 또는 Chrome으로 열어야 합니다.');
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } } });
    video.srcObject = stream;
    await video.play();
    await initialize();
    if (document.hidden) throw new Error('화면이 숨겨졌습니다. 돌아온 뒤 카메라를 다시 켜 주세요.');
    lastVideo = -1; lastDetect = 0; resetTrackingStats(); ring = []; predictionWindow = [];
    $('cue').textContent = '한 손을 화면 안에 보여 주세요';
    stream.getVideoTracks()[0].onended = () => stopCamera();
    raf = requestAnimationFrame(loop);
    if (lessonActive && model) {
      predicting = true;
      lessonQuestion = 0; lessonCorrect = 0; lessonHearts = 3; lessonXPStart = 0;
      nextLessonQuestion();
    }
    if (lessonActive && !model) {
      lessonActive = false; $('lessonPrompt').hidden = true;
      showToast('먼저 두 동작의 데이터를 모아 모델을 학습해 주세요.');
    }
  } catch (error) {
    stopCamera();
    if (lessonActive) { lessonActive = false; $('lessonPrompt').hidden = true; }
    const message = error.name === 'NotAllowedError' ? '카메라 권한을 허용한 뒤 다시 시도해 주세요.' : error.message;
    showToast(`카메라 시작 실패: ${message}`);
    $('cue').textContent = '카메라를 켜 주세요';
  } finally { loading = false; controls(); }
}
function stopCamera() {
  cancelAnimationFrame(raf);
  stream?.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null; capture = null; predicting = false; ring = [];
  resetTrackingStats(); trackingInfo.textContent = '분석 FPS — · 카메라 꺼짐';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $('cue').textContent = '카메라 꺼짐';
  $('cameraPrediction').hidden = true;
  predictionWindow = [];
  if (!lessonActive) clearPrediction();
  controls();
}
$('start').addEventListener('click', startCamera);
$('stop').addEventListener('click', () => {
  if (lessonActive) { lessonActive = false; $('lessonPrompt').hidden = true; }
  stopCamera(); showToast('카메라를 껐어요. 수집한 데이터는 저장되어 있어요.');
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && stream) {
    if (lessonActive) { lessonActive = false; $('lessonPrompt').hidden = true; }
    stopCamera(); showToast('화면이 전환되어 카메라를 껐어요.');
  }
});
window.addEventListener('pagehide', stopCamera);

// Capture and model feature extraction (retains the original gesture model design).
function abortCapture(message) {
  capture = null; ring = []; $('cue').textContent = '다시 기록해 주세요'; showToast(message); controls();
}
for (let c = 0; c < 2; c++) {
  $(`record${c}`).addEventListener('click', () => {
    predicting = false; clearPrediction(); ring = [];
    capture = { label: c, start: performance.now() + 3000, frames: [], attempts: 0, missing: 0 };
    controls(); showToast('3초 뒤 기록을 시작해요.');
  });
  $(`name${c}`).addEventListener('change', async () => {
    const name = $(`name${c}`).value.trim();
    if (!name || name === names[1 - c]) {
      $(`name${c}`).value = names[c]; showToast('두 동작에 서로 다른 이름을 입력해 주세요.'); return;
    }
    const oldName = names[c];
    names[c] = name; appState.names = names.slice();
    if (isFavorite(oldName)) appState.favorites = appState.favorites.map(item => item === oldName ? name : item);
    if (appState.modelReady) showToast('동작 이름을 바꿨어요. 이미 학습한 동작 자체는 바뀌지 않아요.');
    await saveSamples(); saveAppState(); ring = []; clearPrediction(); renderDashboard(); controls();
  });
}
function resample(frames) {
  const start = frames[0].t, end = frames.at(-1).t; let j = 0;
  return Array.from({ length: STEPS }, (_, i) => {
    const t = start + (end - start) * i / (STEPS - 1);
    while (j < frames.length - 2 && frames[j + 1].t < t) j++;
    const a = frames[j], b = frames[j + 1], u = (t - a.t) / (b.t - a.t || 1);
    return a.v.map((value, index) => value + (b.v[index] - value) * u);
  });
}
const FEATURES_PER_STEP = 65;
function features(sequence) {
  const origin = sequence[0];
  return sequence.flatMap(frame => {
    const palm = [5, 9, 17].map(index => Math.hypot(frame[index * 3] - frame[0], frame[index * 3 + 1] - frame[1], frame[index * 3 + 2] - frame[2]));
    const scale = Math.max(0.025, palm.reduce((a, b) => a + b, 0) / palm.length);
    const shape = frame.map((value, index) => (value - frame[index % 3]) / scale * 0.5);
    return [...shape, (frame[0] - origin[0]) * 3, (frame[1] - origin[1]) * 3];
  });
}
function draw(points) {
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!points) return;
  ctx.fillStyle = '#8ff0a5';
  points.forEach(point => { ctx.beginPath(); ctx.arc(point.x * canvas.width, point.y * canvas.height, 4, 0, Math.PI * 2); ctx.fill(); });
}
function stablePrediction(probs) {
  const winner = probs[0] > probs[1] ? 0 : 1;
  const confidence = probs[winner];
  predictionWindow.push({ winner, confidence });
  if (predictionWindow.length > 4) predictionWindow.shift();
  if (predictionWindow.length < 4) return null;
  const votes = [0, 0];
  const sum = [0, 0];
  for (const item of predictionWindow) { votes[item.winner]++; sum[item.winner] += item.confidence; }
  const chosen = votes[0] >= votes[1] ? 0 : 1;
  const average = sum[chosen] / Math.max(1, votes[chosen]);
  if (votes[chosen] < 3 || average < STABLE_CONFIDENCE) return null;
  return { winner: chosen, confidence: average };
}
function processFrame(points, now) {
  draw(points);
  if (capture && now < capture.start) { $('cue').textContent = `준비 ${Math.ceil((capture.start - now) / 1000)}`; return; }
  if (capture) capture.attempts++;
  if (!points) {
    if (capture) {
      capture.missing++;
      const last = capture.frames.at(-1)?.t ?? capture.start;
      if (now - last > MAX_GAP) abortCapture('손 추적이 끊겨 이번 기록은 저장하지 않았어요. 밝은 곳에서 다시 시도해 주세요.');
      else $('cue').textContent = '손 추적 복구 대기 · 기록 중';
    } else {
      if (ring.length && now - ring.at(-1).t > MAX_GAP) { ring = []; predictionWindow = []; }
      $('cue').textContent = '한 손을 보여 주세요';
      if (lessonActive) $('lessonFeedback').textContent = '손이 화면에 잘 보이도록 위치를 조절해 주세요.';
    }
    return;
  }
  const frame = { t: now, v: points.flatMap(point => [1 - point.x, point.y, point.z]) };
  if (capture) {
    const frames = capture.frames;
    if ((frames.length && now - frames.at(-1).t > MAX_GAP) || (!frames.length && now - capture.start > MAX_GAP)) return abortCapture('카메라 추적이 불안정해 저장하지 않았어요. 다시 기록해 주세요.');
    frames.push(frame); $('cue').textContent = `기록 중 · ${names[capture.label]}`;
    if (now - capture.start >= DURATION) {
      if (frames.length < 12) return abortCapture('관찰한 좌표가 부족해요. 조금 더 밝은 곳에서 시도해 주세요.');
      if (capture.missing / Math.max(1, capture.attempts) > MAX_MISSING_RATIO) return abortCapture('손을 놓친 비율이 높아 저장하지 않았어요. 손을 화면에 유지해 주세요.');
      const sequence = resample(frames);
      const label = capture.label, repaired = capture.missing > 0;
      data[label].push(sequence); capture = null;
      saveSamples(); $('training').textContent = '데이터를 추가했어요. 목표 횟수를 모은 뒤 모델을 학습해 주세요.';
      $('cue').textContent = '저장 완료'; showToast(`${names[label]} ${data[label].length}회 기록 완료${repaired ? ' · 짧은 손 추적 누락 보정' : ''}`); controls();
    }
    return;
  }
  $('cue').textContent = predicting ? '손동작을 조금 더 유지해 주세요' : '손 인식 중';
  if (!predicting || !model) return;
  if (ring.length && now - ring.at(-1).t > MAX_GAP) { ring = []; predictionWindow = []; clearPrediction('손 추적이 끊겼어요. 다시 보여 주세요.'); }
  ring.push(frame);
  while (ring.length > 2 && ring[1].t < now - DURATION) ring.shift();
  if (ring.length < 8 || now - ring[0].t < DURATION || now - lastPredict < 250) return;
  lastPredict = now;
  if (trackingSamples.length && trackingSamples.filter(sample => !sample.found).length / trackingSamples.length > MAX_MISSING_RATIO) {
    $('prediction').textContent = '손이 잘 보이도록 조명과 위치를 조절해 주세요.';
    return;
  }
  const sequence = resample(ring);
  const probs = tf.tidy(() => Array.from(model.predict(tf.tensor2d([features(sequence)])).dataSync()));
  for (let c = 0; c < 2; c++) { $(`p${c}`).textContent = `${(probs[c] * 100).toFixed(1)}%`; $(`m${c}`).value = probs[c]; }
  const stable = stablePrediction(probs);
  if (!stable) {
    $('prediction').textContent = '분석 중 · 동작을 조금 더 유지해 주세요.';
    $('cameraPrediction').hidden = true;
    return;
  }
  const { winner, confidence } = stable;
  const label = names[winner];
  lastPredictedLabel = label;
  lastStableLabel = winner;
  $('prediction').textContent = `${label} · 안정적으로 인식됨 (${Math.round(confidence * 100)}%)`;
  $('cameraPrediction').textContent = `${label} · ${Math.round(confidence * 100)}%`;
  $('cameraPrediction').hidden = false;
  $('lookupPrediction').disabled = false;
  $('favoritePrediction').disabled = false;
  updateFavoriteButton();
  addRecognitionHistory(label, confidence);
  if (lessonActive) evaluateLessonAnswer(winner, confidence, now);
}
function loop(now) {
  if (!stream) return;
  try {
    if (!training && capture && expiredCapture(now)) abortCapture('손 추적 또는 카메라가 끊겨 저장하지 않았어요. 다시 기록해 주세요.');
    if (!training && predicting && ring.length && now - ring.at(-1).t > MAX_GAP) { ring = []; predictionWindow = []; }
    if (!training && video.readyState >= 2 && video.currentTime !== lastVideo && now - lastDetect >= DETECT_INTERVAL) {
      lastVideo = video.currentTime; lastDetect = now;
      const points = detector.detectForVideo(video, now).landmarks[0];
      trackingSamples.push({ t: now, found: Boolean(points) });
      while (trackingSamples.length && trackingSamples[0].t < now - 1000) trackingSamples.shift();
      updateTrackingStats(now, Boolean(points));
      processFrame(points, now);
    }
  } catch (error) {
    stopCamera(); showToast(`손 추적 오류: ${error.message}`); return;
  }
  raf = requestAnimationFrame(loop);
}

// ---------- Train the two-class personal model ----------
$('train').addEventListener('click', async () => {
  if (!tf) {
    showToast('먼저 카메라를 한 번 켜서 인식 도구를 준비해 주세요.');
    return;
  }
  training = true; predicting = false; ring = []; clearPrediction(); controls();
  resetTrackingStats(); trackingInfo.textContent = '분석 FPS — · 모델 학습 중';
  model?.dispose(); model = null; appState.modelReady = false; appState.trainedCounts = null;
  $('progress').value = 0;
  let candidate, x, y;
  try {
    const rows = data.flatMap((sequences, label) => sequences.map(sequence => ({ x: features(sequence), y: label })));
    tf.util.shuffle(rows);
    x = tf.tensor2d(rows.map(row => row.x));
    y = tf.tensor2d(rows.map(row => row.y === 0 ? [1, 0] : [0, 1]));
    candidate = tf.sequential();
    candidate.add(tf.layers.dense({ inputShape: [STEPS * FEATURES_PER_STEP], units: 12, activation: 'relu', kernelRegularizer: tf.regularizers.l2({ l2: 0.001 }) }));
    candidate.add(tf.layers.dense({ units: 2, activation: 'softmax' }));
    candidate.compile({ optimizer: tf.train.adam(0.003), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    await candidate.fit(x, y, { epochs: 60, batchSize: 8, shuffle: true, yieldEvery: 'batch', callbacks: {
      onEpochEnd: async (epoch, logs) => {
        if (!Number.isFinite(logs.loss)) throw new Error('학습 값이 안정적이지 않아요. 데이터를 초기화하고 다시 기록해 주세요.');
        $('progress').value = epoch + 1;
        $('training').textContent = `${epoch + 1} / 60 단계 · 학습 데이터 정확도 ${((logs.acc ?? logs.accuracy ?? 0) * 100).toFixed(0)}%`;
        await tf.nextFrame();
      }
    }});
    model = candidate; candidate = null;
    try {
      await model.save(TF_MODEL_KEY);
      appState.modelReady = true;
      appState.trainedCounts = data.map(items => items.length);
      saveAppState();
      $('training').textContent = '학습 완료 · 다음 방문에도 모델을 불러올 수 있어요.';
    } catch {
      appState.modelReady = true;
      appState.trainedCounts = data.map(items => items.length);
      saveAppState();
      $('training').textContent = '학습 완료 · 브라우저가 모델 저장을 허용하지 않아 이 화면에서만 유지될 수 있어요.';
    }
    showToast('🎉 나만의 수화 인식 모델을 만들었어요!');
    selectTab('predict');
  } catch (error) {
    $('training').textContent = `학습 실패: ${error.message}`;
    showToast('모델 학습에 실패했어요. 수집 데이터와 네트워크를 확인해 주세요.');
  } finally {
    x?.dispose(); y?.dispose(); candidate?.dispose(); training = false; ring = []; resetTrackingStats(); controls(); renderDashboard();
  }
});
$('predict').addEventListener('click', () => {
  if (!model) return;
  predicting = !predicting; ring = []; predictionWindow = [];
  clearPrediction(predicting ? '손 모양이나 움직임을 1.5초 동안 보여 주세요.' : '실시간 인식을 멈췄어요.');
  controls();
});
$('reset').addEventListener('click', async () => {
  if (!confirm('저장한 학습 데이터와 모델을 모두 지울까요?')) return;
  data = [[], []]; model?.dispose(); model = null; appState.modelReady = false; appState.trainedCounts = null;
  try { await dbDelete(DATA_KEY); } catch { /* ignore unavailable storage */ }
  try { await tf?.io.removeModel(TF_MODEL_KEY); } catch { /* model may not exist */ }
  saveAppState(); predicting = false; ring = []; $('progress').value = 0; $('training').textContent = '학습 데이터 대기 중';
  clearPrediction(); controls(); renderDashboard(); showToast('학습 데이터와 모델을 초기화했어요.');
});
$('lookupPrediction').addEventListener('click', () => { if (lastPredictedLabel) searchDictionary(lastPredictedLabel); });
$('favoritePrediction').addEventListener('click', () => { if (lastPredictedLabel) toggleFavorite(lastPredictedLabel); });
$('clearHistory').addEventListener('click', () => {
  if (!appState.history.length) return;
  if (!confirm('최근 인식 기록을 모두 지울까요?')) return;
  appState.history = []; lastLoggedLabel = null; saveAppState(); renderHistory(); showToast('최근 인식 기록을 지웠어요.');
});
function changeTarget(value) {
  const number = Number(value);
  if (!Number.isInteger(number) || number < 1 || number > 100) { $('target').value = target; showToast('목표 횟수는 1~100 사이로 입력해 주세요.'); return; }
  target = number; $('target').value = number; saveSamples(); saveAppState(); controls();
}
$('target').addEventListener('change', () => changeTarget($('target').value));
for (const number of [5, 10, 20]) $(`goal${number}`).addEventListener('click', () => changeTarget(number));

// ---------- Camera quiz lesson ----------
function updateHearts() { $('lessonHearts').textContent = `${'❤️ '.repeat(Math.max(0, lessonHearts))}${'🖤 '.repeat(Math.max(0, 3 - lessonHearts))}`.trim(); }
function nextLessonQuestion() {
  if (!lessonActive) return;
  lessonQuestion++;
  if (lessonQuestion > 5) return finishLesson();
  lessonTarget = lessonQuestion === 1 ? Math.floor(Math.random() * 2) : 1 - lessonTarget;
  lessonAnswered = false;
  lessonLastAttemptLabel = null;
  $('lessonQuestionCount').textContent = `문제 ${lessonQuestion} / 5`;
  $('lessonTarget').textContent = names[lessonTarget];
  $('lessonFeedback').textContent = '이 수화를 카메라 앞에서 보여 주세요.';
  updateHearts();
  ring = []; predictionWindow = []; lastLessonEvalAt = 0;
}
function evaluateLessonAnswer(winner, confidence, now) {
  if (!lessonActive || lessonAnswered || now - lastLessonEvalAt < 500 || lessonLastAttemptLabel === winner) return;
  lastLessonEvalAt = now;
  lessonLastAttemptLabel = winner;
  if (winner === lessonTarget) {
    lessonAnswered = true; lessonCorrect++;
    lessonXPStart += 5; addXP(5, '정답');
    $('lessonFeedback').textContent = `정답이에요! ${names[winner]} 동작을 잘 보여줬어요. +5 XP`;
    $('lessonTarget').textContent = '정답! 잘했어요 🎉';
    setTimeout(() => { if (lessonActive) nextLessonQuestion(); }, 1000);
  } else {
    lessonHearts--;
    updateHearts();
    $('lessonFeedback').textContent = `거의 다 왔어요! 목표는 “${names[lessonTarget]}”예요. 다시 천천히 해봐요.`;
    if (lessonHearts <= 0) {
      lessonHearts = 3; updateHearts();
      $('lessonFeedback').textContent = '잠깐 숨을 고르고 다시 도전해 봐요. 정답을 맞힐 때까지 연습할 수 있어요!';
    }
  }
}
function finishLesson() {
  lessonActive = false; predicting = false;
  appState.lessonsCompleted = (appState.lessonsCompleted || 0) + 1;
  addXP(5, '미션 완료 보너스');
  const bonus = 5;
  $('earnedXP').textContent = `+${lessonXPStart + bonus} XP`;
  $('completeSummary').textContent = `5문제 중 ${lessonCorrect}문제를 맞혔어요. 오늘도 수화 표현을 연습했네요!`;
  $('lessonPrompt').hidden = true;
  stopCamera();
  $('lessonComplete').hidden = false;
  renderDashboard(); saveAppState();
}
$('startLesson').addEventListener('click', () => {
  selectScreen('camera');
  if (!appState.modelReady) {
    selectTab('collect');
    showToast('먼저 카메라로 두 동작을 등록하고 모델을 학습해 주세요.');
    return;
  }
  lessonActive = true; lessonQuestion = 0; lessonCorrect = 0; lessonHearts = 3; lessonXPStart = 0; lessonLastAttemptLabel = null;
  $('lessonPrompt').hidden = false; updateHearts();
  if (stream) {
    if (model) { predicting = true; nextLessonQuestion(); }
    else { stopCamera(); startCamera(); }
  } else startCamera();
});
$('quitLesson').addEventListener('click', () => {
  lessonActive = false; $('lessonPrompt').hidden = true; stopCamera(); selectScreen('learn'); showToast('오늘의 연습을 종료했어요.');
});
$('completeClose').addEventListener('click', () => { $('lessonComplete').hidden = true; selectScreen('learn'); });
function selectTab(mode) {
  const collect = mode === 'collect';
  $('collectPanel').hidden = !collect;
  $('predictPanel').hidden = collect;
  $('collectTab').classList.toggle('active', collect);
  $('predictTab').classList.toggle('active', !collect);
  $('collectTab').setAttribute('aria-selected', String(collect));
  $('predictTab').setAttribute('aria-selected', String(!collect));
  if (collect) { predicting = false; ring = []; predictionWindow = []; clearPrediction(); }
  controls();
}
$('collectTab').addEventListener('click', () => selectTab('collect'));
$('predictTab').addEventListener('click', () => selectTab('predict'));

// ---------- PWA install ----------
window.addEventListener('beforeinstallprompt', event => {
  event.preventDefault(); deferredInstallPrompt = event; $('installButton').hidden = false;
});
$('installButton').addEventListener('click', async () => {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null; $('installButton').hidden = true;
});
window.addEventListener('appinstalled', () => { $('installButton').hidden = true; showToast('VietSign을 홈 화면에 설치했어요!'); });
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {
  window.addEventListener('load', () => navigator.serviceWorker.register('./sw.js').catch(() => {}));
}

// ---------- App boot ----------
async function boot() {
  readAppState();
  await loadSamples();
  for (let i = 0; i < 2; i++) $(`name${i}`).value = names[i];
  $('target').value = target;
  document.querySelectorAll('[data-daily-goal]').forEach(button => button.classList.toggle('selected', Number(button.dataset.dailyGoal) === Number(appState.dailyGoal)));
  renderSearchHistory();
  renderDashboard();
  controls();
  if (!appState.modelReady) $('training').textContent = '동작 데이터를 모은 뒤 모델을 학습해 주세요.';
}
boot();
