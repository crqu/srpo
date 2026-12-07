const debate = document.querySelector('#debate-demo');
const panels = [...debate.querySelectorAll('[data-debate-panel]')];
const steps = [...debate.querySelectorAll('[data-debate-step]')];
const historySteps = [...debate.querySelectorAll('[data-history-step]')];
const playDebate = debate.querySelector('[data-debate-play]');
const debateStatus = debate.querySelector('[data-debate-status]');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const roundDuration = [7600, 9400, 8600];
let currentRound = 0;
let playbackEnabled = !reducedMotion.matches;
let inView = false;
let remaining = roundDuration[0];
let roundTimer;
let deadline;

function showRound(index) {
  currentRound = index;
  remaining = roundDuration[index];
  panels.forEach((panel, round) => {
    const active = round === index;
    panel.classList.toggle('is-active', active);
    steps[round].setAttribute('aria-pressed', active);
    historySteps[round].classList.toggle('is-upcoming', round > index);
    if (active) historySteps[round].setAttribute('aria-current', 'step');
    else historySteps[round].removeAttribute('aria-current');
  });
}

function clearRoundTimer() {
  if (roundTimer === undefined) return;
  clearTimeout(roundTimer);
  roundTimer = undefined;
  remaining = Math.max(0, deadline - performance.now());
}

function syncPlayback() {
  const playing = playbackEnabled && inView && !document.hidden;
  debate.classList.toggle('is-playing', playing);
  if (!playing) {
    clearRoundTimer();
    return;
  }
  if (roundTimer !== undefined) return;
  deadline = performance.now() + remaining;
  roundTimer = setTimeout(() => {
    roundTimer = undefined;
    showRound((currentRound + 1) % panels.length);
    syncPlayback();
  }, remaining);
}

function setPlayback(enabled) {
  playbackEnabled = enabled;
  playDebate.textContent = enabled ? 'Pause animation' : 'Play animation';
  syncPlayback();
}

steps.forEach((step, index) => step.addEventListener('click', () => {
  clearRoundTimer();
  showRound(index);
  debateStatus.textContent = `Round ${index + 1}. ${panels[index].querySelector('h3').textContent}.`;
  syncPlayback();
}));
playDebate.addEventListener('click', () => setPlayback(!playbackEnabled));
reducedMotion.addEventListener('change', event => {
  if (event.matches) setPlayback(false);
});
document.addEventListener('visibilitychange', syncPlayback);

showRound(0);
debate.classList.add('is-enhanced');
debate.querySelector('[data-debate-controls]').hidden = false;
setPlayback(playbackEnabled);
const observer = new IntersectionObserver(([entry]) => {
  inView = entry.intersectionRatio >= 0.12;
  syncPlayback();
}, { threshold: 0.12 });
observer.observe(debate);
