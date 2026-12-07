const probability = document.querySelector('#probability');
const probabilityValue = document.querySelector('#probability-value');
const volunteerPayoff = 0.6;
const riskAversion = 2;
const scoreRows = [
  {
    wait: document.querySelector('#neutral-wait'),
    volunteer: document.querySelector('#neutral-volunteer'),
    choice: document.querySelector('#neutral-choice'),
  },
  {
    wait: document.querySelector('#adjusted-wait'),
    volunteer: document.querySelector('#adjusted-volunteer'),
    choice: document.querySelector('#adjusted-choice'),
  },
];

function showScores(row, waitPayoff) {
  const tied = Math.abs(waitPayoff - volunteerPayoff) < 1e-10;
  const shouldWait = waitPayoff > volunteerPayoff && !tied;
  const shouldVolunteer = waitPayoff < volunteerPayoff && !tied;
  const roundedTie = !tied && waitPayoff.toFixed(2) === volunteerPayoff.toFixed(2);
  const decimals = roundedTie ? 3 : 2;
  row.wait.textContent = waitPayoff.toFixed(decimals);
  row.volunteer.textContent = volunteerPayoff.toFixed(decimals);
  row.wait.classList.toggle('preferred', shouldWait || tied);
  row.volunteer.classList.toggle('preferred', shouldVolunteer || tied);
  const choice = shouldWait ? 'Wait' : shouldVolunteer ? 'Volunteer' : 'Either action';
  if (row.choice.textContent !== choice) row.choice.textContent = choice;
}

function updateGame() {
  const percent = probability.valueAsNumber;
  const q = percent / 100;
  const adjustedWait = -Math.log1p(q * Math.expm1(-riskAversion)) / riskAversion;
  probabilityValue.value = `${percent}%`;
  probability.setAttribute('aria-valuetext', `${percent} percent`);
  showScores(scoreRows[0], q);
  showScores(scoreRows[1], adjustedWait);
}

probability.addEventListener('input', updateGame);
probability.disabled = false;
updateGame();

const rolloutVideo = document.querySelector('#rollout-video');
const rolloutControls = document.querySelector('#rollout-controls');
const rolloutPlay = document.querySelector('#rollout-play');
const rolloutSeek = document.querySelector('#rollout-seek');
const rolloutStep = document.querySelector('#rollout-step');
const secondsPerStep = 0.33;
const totalSteps = Number(rolloutSeek.max);

function updateRolloutStep() {
  const step = Math.min(totalSteps, Math.floor(rolloutVideo.currentTime / secondsPerStep + 1e-6) + 1);
  rolloutSeek.value = step;
  rolloutSeek.setAttribute('aria-valuetext', `Step ${step} of ${totalSteps}`);
  rolloutStep.value = `${step} / ${totalSteps}`;
}

function updateRolloutPlay() {
  rolloutPlay.textContent = rolloutVideo.paused ? 'Play rollouts' : 'Pause rollouts';
}

function showRolloutControls() {
  rolloutVideo.controls = false;
  rolloutControls.hidden = false;
  updateRolloutStep();
}

if (rolloutVideo.readyState >= HTMLMediaElement.HAVE_METADATA) showRolloutControls();
else rolloutVideo.addEventListener('loadedmetadata', showRolloutControls, { once: true });

rolloutVideo.addEventListener('timeupdate', updateRolloutStep);
rolloutVideo.addEventListener('seeked', updateRolloutStep);
rolloutVideo.addEventListener('play', updateRolloutPlay);
rolloutVideo.addEventListener('pause', updateRolloutPlay);
rolloutPlay.addEventListener('click', async () => {
  if (!rolloutVideo.paused) {
    rolloutVideo.pause();
    return;
  }
  try {
    await rolloutVideo.play();
  } catch {
    rolloutVideo.controls = true;
    rolloutControls.hidden = true;
  }
});
rolloutSeek.addEventListener('input', () => {
  rolloutVideo.currentTime = (rolloutSeek.valueAsNumber - 1) * secondsPerStep + 0.001;
  updateRolloutStep();
});

const gradientFigure = document.querySelector('#gradient-figure');
const gradientTools = document.querySelector('#gradient-tools');
const gradientMotion = document.querySelector('#gradient-motion');
const gradientMedia = [...gradientFigure.querySelectorAll('[data-animation]')].map(node => {
  const attribute = node.matches('source') ? 'srcset' : 'src';
  return { node, attribute, staticPath: node.getAttribute(attribute) };
});
const gradientReducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let gradientEnabled = !gradientReducedMotion.matches;
let gradientInView = false;

function updateGradientView() {
  const animate = gradientEnabled && gradientInView && !document.hidden;
  for (const { node, attribute, staticPath } of gradientMedia) {
    const path = animate ? node.dataset.animation : staticPath;
    if (node.getAttribute(attribute) !== path) node.setAttribute(attribute, path);
  }
  gradientMotion.textContent = gradientEnabled ? 'Show static plot' : 'Play trajectories';
}

gradientMotion.addEventListener('click', () => {
  gradientEnabled = !gradientEnabled;
  updateGradientView();
});
gradientReducedMotion.addEventListener('change', event => {
  if (event.matches) gradientEnabled = false;
  updateGradientView();
});
document.addEventListener('visibilitychange', updateGradientView);

new IntersectionObserver(([entry]) => {
  gradientInView = entry.intersectionRatio >= 0.2;
  updateGradientView();
}, { threshold: 0.2 }).observe(gradientFigure);

gradientTools.hidden = false;
updateGradientView();

const equationScroll = document.querySelector('.equation-scroll');
const equationHint = document.querySelector('#equation-hint');

function updateEquationScroll() {
  const overflows = equationScroll.scrollWidth > equationScroll.clientWidth + 1;
  equationHint.hidden = !overflows;
  if (overflows) {
    equationScroll.tabIndex = 0;
    equationScroll.setAttribute('aria-describedby', equationHint.id);
  } else {
    equationScroll.removeAttribute('tabindex');
    equationScroll.removeAttribute('aria-describedby');
  }
}

const equationObserver = new ResizeObserver(updateEquationScroll);
equationObserver.observe(equationScroll);
equationObserver.observe(equationScroll.querySelector('math'));
updateEquationScroll();
