const video = document.querySelector('#referring-demo');
const results = document.querySelector('.results');
const scenes = document.querySelector('.demo-scenes');
const chapters = [...scenes.querySelectorAll('button')];
const narrow = matchMedia(video.querySelector('source[media]').media);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const desktopPoster = video.poster;
let resumeAt = 0;

const downloads = document.querySelector('.downloads');
if (downloads) {
  document.addEventListener('click', event => {
    if (!downloads.contains(event.target) || event.target.closest('a')) downloads.open = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && downloads.open) {
      downloads.open = false;
      downloads.querySelector('summary').focus();
    }
  });
}

function setPoster() {
  video.poster = narrow.matches ? video.dataset.mobilePoster : desktopPoster;
}

function changeSource(url) {
  resumeAt = video.currentTime || resumeAt;
  const playing = !video.paused;
  if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
  if (url) {
    video.src = url;
  } else {
    video.removeAttribute('src');
    video.load(); // Re-evaluate the media query on the two MP4 sources.
  }
  if (playing) playVideo();
}

setPoster();
narrow.addEventListener('change', () => {
  setPoster();
  changeSource();
});

function playVideo() {
  // Native controls remain available if the browser blocks autoplay.
  video.play().catch(() => {});
}

function currentScene() {
  return chapters.reduce((active, button, index) =>
    Number(button.dataset.start) <= video.currentTime ? index : active, 0);
}

function showChapter(button) {
  // Move only the horizontal strip during playback, never the page.
  const strip = scenes.getBoundingClientRect();
  const item = button.getBoundingClientRect();
  if (item.left < strip.left || item.right > strip.right) {
    scenes.scrollBy({
      left: item.left < strip.left ? item.left - strip.left - 4 : item.right - strip.right + 4,
      behavior: reducedMotion.matches ? 'instant' : 'smooth'
    });
  }
}

function markScene() {
  const current = chapters[currentScene()];
  if (current.hasAttribute('aria-current')) return;
  scenes.querySelector('[aria-current]')?.removeAttribute('aria-current');
  current.setAttribute('aria-current', 'time');
  showChapter(current);
}

async function enableChapters() {
  const src = video.currentSrc;
  // Some static preview servers ignore byte ranges. In that case only,
  // use the complete local clip so native scrubbing and chapter jumps work.
  if (src.startsWith('http') && (!video.seekable.length || !video.seekable.end(0))) {
    try {
      const response = await fetch(src);
      if (!response.ok) return;
      const clip = await response.blob();
      if (video.currentSrc === src) changeSource(URL.createObjectURL(clip));
    } catch {
      // The browser can still play the original stream from start to finish.
      if (video.currentSrc === src) results.hidden = true;
    }
    return;
  }
  if (resumeAt) video.currentTime = resumeAt;
  resumeAt = 0;
  results.hidden = false;
  markScene();
}

function jumpToScene(index) {
  const button = chapters[(index + chapters.length) % chapters.length];
  resumeAt = 0;
  video.currentTime = Number(button.dataset.start);
  playVideo();
  if (video.getBoundingClientRect().top < -12) video.scrollIntoView({block: 'start'});
}
chapters.forEach((button, index) => button.addEventListener('click', () => jumpToScene(index)));
results.querySelector('.previous').addEventListener('click', () => jumpToScene(currentScene() - 1));
results.querySelector('.next').addEventListener('click', () => jumpToScene(currentScene() + 1));
matchMedia('(max-width: 760px)').addEventListener('change', () => showChapter(chapters[currentScene()]));
video.addEventListener('timeupdate', markScene);
video.addEventListener('loadedmetadata', enableChapters);
if (video.readyState >= 1) enableChapters();

// Start once on arrival. A visitor who pauses the demo stays in control.
if ('IntersectionObserver' in window && !reducedMotion.matches
    && !navigator.connection?.saveData) {
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.intersectionRatio >= 0.5) {
      observer.disconnect();
      if (video.paused && !video.played.length) playVideo();
    }
  }, { threshold: 0.5 });
  observer.observe(video);
}
