const root = document.querySelector('.article-content');
const toc = document.querySelector('.outline');
const expanded = Number(document.querySelector('#chapters').dataset.open);
let current, count = 0;
for (const node of Array.from(root.childNodes)) {
  if (node.nodeName === 'H2') {
    const title = node.textContent.trim().replace(/^[一二三四五六七八九十]+、/, '');
    const section = document.createElement('details');
    section.open = count++ < expanded;
    section.id = node.id || 'section-' + count;
    const label = document.createElement('summary');
    label.textContent = title;
    section.append(label);
    node.replaceWith(section);
    current = document.createElement('div');
    section.append(current);
    const link = document.createElement('a');
    link.href = '#' + section.id;
    link.textContent = title;
    link.addEventListener('click', () => { section.open = true; });
    toc.append(link);
  } else if (current) current.append(node);
}
function reveal() {
  const el = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (!el) return;
  const section = el.closest('details');
  if (section) section.open = true;
  el.scrollIntoView();
}
window.addEventListener('hashchange', reveal);
if (location.hash) reveal();
for (const frame of root.querySelectorAll('iframe')) frame.loading='lazy';
for (const image of root.querySelectorAll('img')) image.loading='lazy';
for (const video of root.querySelectorAll('video')) {
  if (document.querySelector('.paper > video')) video.remove();
}

const mobile = document.createElement('details');
mobile.className='mobile-menu';
const label=document.createElement('summary');
label.textContent=toc.firstElementChild.textContent;
mobile.append(label);
for (const link of toc.querySelectorAll('a')) {
  const copy=link.cloneNode(true);
  copy.addEventListener('click', () => {
    mobile.open=false;
    const target=document.getElementById(decodeURIComponent(copy.hash.slice(1)));
    if (target && target.tagName==='DETAILS') target.open=true;
  });
  mobile.append(copy);
}
document.querySelector('.top').after(mobile);
