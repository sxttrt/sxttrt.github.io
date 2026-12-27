const root = document.querySelector('.article-content');
const toc = document.querySelector('.outline');
const sections = [...root.querySelectorAll('h2')];
for (const [i, section] of sections.entries()) {
  if (!section.id) section.id = 'section-' + i;
  const link = document.createElement('a');
  link.href = '#' + section.id;
  link.textContent = section.textContent.trim().replace(/^[一二三四五六七八九十]+、/, '');
  toc.append(link);
}
const links = [...toc.querySelectorAll('a')];
const mobile = document.createElement('nav');
mobile.className = 'jump';
for (const link of links.slice(1)) mobile.append(link.cloneNode(true));
document.querySelector('.top').after(mobile);
function highlight() {
  let current = 0;
  sections.forEach((el,i) => { if(el.getBoundingClientRect().top <= 96)current=i+1; });
  for(const [i,a] of links.entries())a.classList.toggle('current',i===current);
}
window.addEventListener('scroll',highlight,{passive:true});
highlight();
for (const frame of root.querySelectorAll('iframe')) frame.loading='lazy';
for (const image of root.querySelectorAll('img')) {
  image.loading='lazy';
  if(!image.closest('a') && image.getAttribute('src')?.startsWith('/')){
    const a=document.createElement('a');
    a.href=image.src;
    a.title=document.documentElement.lang==='zh-cn'?'查看原图':'View full image';
    image.replaceWith(a);
    a.append(image);
  }
}
if(document.querySelector('.paper > video')) {
  for (const video of root.querySelectorAll('video')) video.remove();
}

for (const table of root.querySelectorAll('table')) {
  if (table.closest('.table-wrapper')) continue;
  const wrapper = document.createElement('div');
  wrapper.className = 'table-wrapper';
  table.replaceWith(wrapper);
  wrapper.append(table);
}
