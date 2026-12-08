// The browser chat page (single file, no external resources).
#pragma once
static const char* const kWebPage = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dopplers Bakery</title>
<style>
:root{--bg:#ffffff;--fg:#1f2328;--mut:#6b7280;--panel:#f4f4f5;--bub:#eaf1ff;--line:#e4e4e7;--acc:#2563eb;--acc2:#1d4ed8;--err:#b42318;--shadow:0 2px 12px rgba(0,0,0,.08)}
@media(prefers-color-scheme:dark){:root{--bg:#17181b;--fg:#ececf1;--mut:#9ca3af;--panel:#23252a;--bub:#26324d;--line:#33363d;--acc:#4f8bff;--acc2:#3b76ea;--err:#ff8a80;--shadow:0 2px 12px rgba(0,0,0,.4)}}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--fg);font:16px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif;display:flex;flex-direction:column}
header{padding:12px 20px;display:flex;align-items:center;gap:10px;border-bottom:1px solid var(--line);font-weight:600}
header .dot{width:10px;height:10px;border-radius:50%;background:var(--acc)}
header span.sub{color:var(--mut);font-weight:400;font-size:13px}
#log{flex:1;overflow-y:auto;padding:20px 0 8px}
.wrap{max-width:780px;margin:0 auto;padding:0 16px}
.msg{margin:14px 0;display:flex;flex-direction:column}
.msg.user{align-items:flex-end}.msg.assistant,.msg.result{align-items:flex-start}
.bubble{max-width:88%;white-space:pre-wrap;word-wrap:break-word;padding:10px 14px;border-radius:18px}
.user .bubble{background:var(--bub);border-bottom-right-radius:6px}
.assistant .bubble{padding-left:2px}
.note{color:var(--err);font-size:14px;margin:8px 0;user-select:text;white-space:pre-wrap}
.note.info{color:var(--mut)}
.copy{margin-top:4px;border:0;background:transparent;color:var(--mut);border-radius:8px;padding:4px 7px;cursor:pointer;display:inline-flex;align-items:center;gap:5px;font:13px inherit}
.copy:hover{background:var(--panel);color:var(--fg)}.copy.ok{color:var(--acc)}
.media{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.media img{max-width:min(420px,100%);max-height:420px;border-radius:14px;display:block;cursor:zoom-in;box-shadow:var(--shadow)}
.user .media{justify-content:flex-end}
.media video{max-width:min(520px,100%);max-height:420px;border-radius:14px;display:block;box-shadow:var(--shadow)}
.acts{display:flex;gap:4px;margin-top:4px}
.acts button{border:0;background:transparent;color:var(--mut);font:13px inherit;padding:3px 7px;border-radius:8px;cursor:pointer}
.acts button:hover{background:var(--panel);color:var(--fg)}
.chip video{width:100%;height:100%;object-fit:cover;display:block}
.md.bubble{white-space:normal}
.md .p{white-space:pre-wrap;margin:0 0 10px}
.md>:last-child{margin-bottom:0}
.md .h{font-weight:600;margin:12px 0 6px}.md .h1{font-size:21px}.md .h2{font-size:19px}.md .h3{font-size:17px}
.md ul,.md ol{margin:0 0 10px;padding-left:24px}.md li{margin:2px 0}
.md code{background:var(--panel);border-radius:5px;padding:1px 5px;font:14px Consolas,monospace}
.md .code{position:relative;margin:0 0 10px}
.md pre{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 12px;margin:0;overflow-x:auto}
.md pre code{background:none;padding:0;white-space:pre}
.md .code .copy{position:absolute;top:4px;right:4px;margin:0;background:var(--bg)}
.md table{border-collapse:collapse;margin:0 0 10px;display:block;overflow-x:auto}
.md th,.md td{border:1px solid var(--line);padding:4px 10px;text-align:left}
.md hr{border:0;border-top:1px solid var(--line);margin:12px 0}
.md a{color:var(--acc)}
/* inside the app window: no page header, and light like the rest of the window */
:root.app{--bg:#ffffff;--fg:#1f2328;--mut:#6b7280;--panel:#f4f4f5;--bub:#eaf1ff;--line:#e4e4e7;--acc:#2563eb;--acc2:#1d4ed8;--err:#b42318;--shadow:0 2px 12px rgba(0,0,0,.08)}
:root.app header{display:none}
.media audio{width:380px;max-width:100%;height:40px}
.thinking{display:inline-flex;gap:4px;padding:8px 2px}
.thinking i{width:7px;height:7px;border-radius:50%;background:var(--mut);animation:b 1.2s infinite ease-in-out}
.thinking i:nth-child(2){animation-delay:.15s}.thinking i:nth-child(3){animation-delay:.3s}
@keyframes b{0%,60%,100%{opacity:.25;transform:translateY(0)}30%{opacity:1;transform:translateY(-3px)}}
.status{color:var(--mut);font-size:13px;margin:2px 2px 0}
.empty{text-align:center;color:var(--mut);margin-top:18vh}
.empty h2{color:var(--fg);font-weight:600;margin:0 0 6px}
footer{padding:8px 16px 18px}
#composer{max-width:780px;margin:0 auto;background:var(--panel);border:1px solid var(--line);border-radius:26px;padding:10px 10px 8px 12px;box-shadow:var(--shadow);transition:border-color .15s}
#composer.drag{border-color:var(--acc);outline:2px dashed var(--acc);outline-offset:3px}
#chips{display:flex;gap:8px;flex-wrap:wrap;padding:2px 2px 8px}
#chips:empty{display:none}
.chip{position:relative;width:64px;height:64px;border-radius:12px;overflow:hidden;border:1px solid var(--line);background:var(--bg)}
.chip img{width:100%;height:100%;object-fit:cover;display:block}
.chip.up{opacity:.5}
.chip button{position:absolute;top:2px;right:2px;width:20px;height:20px;border-radius:50%;border:0;background:rgba(0,0,0,.65);color:#fff;font-size:13px;line-height:20px;padding:0;cursor:pointer}
.row{display:flex;align-items:flex-end;gap:6px}
textarea{flex:1;resize:none;border:0;outline:0;background:transparent;color:var(--fg);font:inherit;max-height:200px;padding:7px 2px;min-height:38px}
.rb{width:38px;height:38px;border-radius:50%;border:0;cursor:pointer;display:grid;place-items:center;flex:none}
#plus{background:transparent;color:var(--fg);font-size:26px;font-weight:300}
#plus:hover{background:var(--line)}
#send{background:var(--acc);color:#fff}#send:hover{background:var(--acc2)}
#send:disabled{background:var(--line);color:var(--mut);cursor:default}
#voice{background:transparent;color:var(--mut)}#voice.on{color:var(--acc)}#voice:hover{background:var(--line)}
#menu{position:fixed;display:none;min-width:230px;background:var(--bg);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);padding:6px;z-index:5}
#menu button,#menu label{display:flex;width:100%;align-items:center;gap:10px;padding:9px 12px;border:0;background:transparent;color:var(--fg);font:inherit;border-radius:9px;cursor:pointer;text-align:left}
#menu button:hover,#menu label:hover{background:var(--panel)}
#menu hr{border:0;border-top:1px solid var(--line);margin:5px 0}
#menu select{margin-left:auto;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:3px 6px;font:inherit}
#big{position:fixed;inset:0;background:rgba(0,0,0,.82);display:none;place-items:center;z-index:9;cursor:zoom-out}
#big img{max-width:94vw;max-height:94vh;border-radius:8px}
</style></head><body>
<header><div class="dot"></div>Dopplers Bakery <span class="sub">chat &mdash; images, music, sound effects, speech</span></header>
<div id="log"><div class="wrap" id="msgs"></div></div>
<footer>
 <div id="composer">
  <div id="chips"></div>
  <div class="row">
   <button class="rb" id="plus" title="Add">+</button>
   <textarea id="inp" rows="1" placeholder="Ask for an image, a song or a sound... drop or paste a picture to edit it"></textarea>
   <button class="rb" id="voice" title="Voice replies"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.5 5.5a9 9 0 0 1 0 13"/></svg></button>
   <button class="rb" id="send" title="Send"><svg id="sendIcon" width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M12 4l7 8h-4.5v8h-5v-8H5z"/></svg></button>
  </div>
 </div>
</footer>
<div id="menu">
 <button id="mUp"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.5l-8.5 8.5a6 6 0 0 1-8.5-8.5L13 3.5a4 4 0 0 1 5.7 5.7l-9 9a2 2 0 0 1-2.8-2.8l8.3-8.3"/></svg>Upload a picture or video&hellip;</button>
 <label><input type="checkbox" id="mVoice">&nbsp; Voice replies <select id="mSpk"><option>Ryan</option><option>Aiden</option><option>Vivian</option><option>Serena</option><option>Uncle_Fu</option><option>Dylan</option><option>Eric</option><option>Ono_Anna</option><option>Sohee</option></select></label>
 <hr><button id="mNew"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg>New chat</button>
</div>
<input type="file" id="file" accept="image/*,video/*,.mkv,.avi,.wmv,.m4v" multiple hidden>
<div id="big"><img alt=""></div>
<script>
const $=id=>document.getElementById(id);
const H={'X-Bakery':'1'};
let st=null,attached=[],busy=false,seen=-1,lastSig='',stick=false;const played=new Set();
const inApp=new URLSearchParams(location.search).has('app');
if(inApp)document.documentElement.classList.add('app');
const post=(u,b)=>fetch(u,{method:'POST',headers:{...H,'Content-Type':'application/json'},body:JSON.stringify(b||{})}).then(r=>r.json());
const COPY_SVG='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>';
const OK_SVG='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
async function copyText(t,btn){
 try{await navigator.clipboard.writeText(t)}catch(e){const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();try{document.execCommand('copy')}catch(_){}a.remove()}
 btn.innerHTML=OK_SVG+' Copied';btn.classList.add('ok');setTimeout(()=>{btn.innerHTML=COPY_SVG;btn.classList.remove('ok')},1500)}
function el(t,c,txt){const e=document.createElement(t);if(c)e.className=c;if(txt!=null)e.textContent=txt;return e}
// ---- Markdown, built as DOM nodes only: nothing the model writes is ever read as HTML
const INLINE=/(`[^`\n]+`)|\*\*(?=\S)([^\n]*?\S)\*\*|\*(?=[^\s*])([^*\n]*?[^\s*])\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()"']+[^\s<>()"'.,;:!?])/g;
function link(url,label){const a=el('a',null,label);a.href=url;a.target='_blank';a.rel='noopener noreferrer';return a}
function inline(to,s){
 let at=0;const re=new RegExp(INLINE.source,'g');let m;
 while((m=re.exec(s))){
  if(m.index>at)to.appendChild(document.createTextNode(s.slice(at,m.index)));
  if(m[1])to.appendChild(el('code',null,m[1].slice(1,-1)));
  else if(m[2]!=null){const b=el('strong');inline(b,m[2]);to.appendChild(b)}
  else if(m[3]!=null){const i=el('em');inline(i,m[3]);to.appendChild(i)}
  else if(m[4]!=null)to.appendChild(link(m[5],m[4]));
  else to.appendChild(link(m[6],m[6]));
  at=re.lastIndex}
 if(at<s.length)to.appendChild(document.createTextNode(s.slice(at)))}
const isFence=l=>/^\s*```/.test(l),isHead=l=>/^#{1,6}\s+/.test(l),isRule=l=>/^\s*([-*_])(\s*\1){2,}\s*$/.test(l),
 isItem=l=>/^\s*([-*•]|\d{1,3}[.)])\s+/.test(l),isTable=(a,b)=>a.includes('|')&&b!=null&&b.includes('-')&&b.includes('|')&&/^[\s|:-]+$/.test(b);
const cells=l=>l.trim().replace(/^\||\|$/g,'').split('|').map(c=>c.trim());
function markdown(text){
 const box=el('div','bubble md'),L=text.replace(/\r/g,'').split('\n');let i=0;
 while(i<L.length){
  const l=L[i];
  if(!l.trim()){i++;continue}
  if(isFence(l)){const code=[];i++;while(i<L.length&&!isFence(L[i]))code.push(L[i++]);i++;
   const w=el('div','code'),pre=el('pre'),t=code.join('\n');pre.appendChild(el('code',null,t));w.appendChild(pre);
   const cb=el('button','copy');cb.title='Copy code';cb.innerHTML=COPY_SVG;cb.onclick=()=>copyText(t,cb);w.appendChild(cb);box.appendChild(w)}
  else if(isHead(l)){const n=l.indexOf(' ');const h=el('div','h h'+Math.min(n,3));inline(h,l.slice(n).trim());box.appendChild(h);i++}
  else if(isRule(l)){box.appendChild(el('hr'));i++}
  else if(isTable(l,L[i+1])){const t=el('table'),row=(line,tag)=>{const tr=el('tr');cells(line).forEach(c=>{const d=el(tag);inline(d,c);tr.appendChild(d)});t.appendChild(tr)};
   row(l,'th');i+=2;while(i<L.length&&L[i].includes('|'))row(L[i++],'td');box.appendChild(t)}
  else if(isItem(l)){const num=/^\s*\d/.test(l),list=el(num?'ol':'ul');if(num)list.start=parseInt(l,10);
   while(i<L.length&&isItem(L[i])&&/^\s*\d/.test(L[i])===num){const li=el('li');inline(li,L[i].replace(/^\s*([-*•]|\d{1,3}[.)])\s+/,''));list.appendChild(li);i++}
   box.appendChild(list)}
  else{const p=[l];i++;while(i<L.length&&L[i].trim()&&!isFence(L[i])&&!isHead(L[i])&&!isItem(L[i])&&!isRule(L[i])&&!isTable(L[i],L[i+1]))p.push(L[i++]);
   const d=el('div','p');p.forEach((line,k)=>{if(k)d.appendChild(document.createTextNode('\n'));inline(d,line)});box.appendChild(d)}
 }
 return box}
// ---- messages
function toBottom(){const log=$('log');log.scrollTop=log.scrollHeight}
function nearBottom(){const log=$('log');return log.scrollHeight-log.scrollTop-log.clientHeight<140}
function media(files){
 if(!files||!files.length)return null;const m=el('div','media');
 const grown=()=>{if(stick)toBottom()};
 files.forEach(f=>{
  if(f.kind==='image'){const i=el('img');i.src=f.url;i.onload=grown;i.onclick=()=>{$('big').firstElementChild.src=f.url;$('big').style.display='grid'};m.appendChild(i)}
  else if(f.kind==='audio'){const a=el('audio');a.controls=true;a.preload='metadata';a.src=f.url;a.dataset.auto='1';m.appendChild(a)}
  else if(f.kind==='video'){const v=el('video');v.controls=true;v.preload='metadata';v.src=f.url;v.onloadedmetadata=grown;m.appendChild(v)}
 });return m}
// inside the app, results can be opened with their program or shown in their folder
function actions(files){
 if(!inApp||!st||!st.canOpen||!files||!files.length)return null;
 const a=el('div','acts');
 files.forEach((f,k)=>{const path=f.url.slice(6),n=files.length>1?' '+(k+1):'';
  [['Open'+n,false],['Show in folder'+n,true]].forEach(([t,folder])=>{const b=el('button',null,t);b.onclick=()=>post('/api/open',{path,folder});a.appendChild(b)})});
 return a}
function message(m){
 if(m.role==='note'||m.role==='info')return el('div','note'+(m.role==='info'?' info':''),m.text);
 const d=el('div','msg '+m.role);
 if(m.text)d.appendChild(m.role==='assistant'?markdown(m.text):el('div','bubble',m.text));
 const md=media(m.files);if(md)d.appendChild(md);
 if(m.role!=='user'){const a=actions(m.files);if(a)d.appendChild(a)}
 if(m.text&&m.role==='assistant'){const cb=el('button','copy');cb.title='Copy';cb.innerHTML=COPY_SVG;cb.onclick=()=>copyText(m.text,cb);d.appendChild(cb)}
 return d}
// only what changed is rebuilt, so that a playing clip or a text selection survives the next update
let nodes=[],tail=null;
function render(s){
 const sig=JSON.stringify([s.messages,s.live,s.busy,s.status]);if(sig===lastSig)return;lastSig=sig;
 const box=$('msgs');stick=nearBottom();
 if(tail){tail.remove();tail=null}
 s.messages.forEach((m,i)=>{
  const key=JSON.stringify(m);if(nodes[i]&&nodes[i].key===key)return;
  const d=message(m);if(nodes[i])nodes[i].el.replaceWith(d);else box.appendChild(d);
  nodes[i]={key,el:d};
  // voice replies play once, when they first appear
  if(m.role==='assistant')d.querySelectorAll('audio[data-auto]').forEach(a=>{const u=a.getAttribute('src');if(!played.has(u)){played.add(u);if(seen>=0&&s.voice)a.play().catch(()=>{})}})
 });
 while(nodes.length>s.messages.length)nodes.pop().el.remove();
 if(s.busy){tail=el('div','msg assistant');if(s.live)tail.appendChild(markdown(s.live));else{const t=el('div','thinking');t.innerHTML='<i></i><i></i><i></i>';tail.appendChild(t)}
  if(s.status)tail.appendChild(el('div','status',s.status));box.appendChild(tail)}
 else if(!s.messages.length){tail=el('div','empty');tail.appendChild(el('h2',null,'What shall we make today?'));tail.appendChild(el('div',null,'Describe a picture, a song, a sound effect — or attach a picture and say how to change it.'));box.appendChild(tail)}
 seen=s.messages.length;
 if(stick)toBottom();
}
function applyBusy(b){busy=b;const sb=$('send');sb.disabled=false;
 $('sendIcon').innerHTML=b?'<rect x="6" y="6" width="12" height="12" rx="2"/>':'<path d="M12 4l7 8h-4.5v8h-5v-8H5z"/>';sb.title=b?'Stop':'Send'}
async function poll(){
 try{const r=await fetch('/api/state',{headers:H});st=await r.json();
  if(document.activeElement!==$('mSpk')){$('mVoice').checked=st.voice;$('mSpk').value=st.speaker}
  $('voice').classList.toggle('on',st.voice);applyBusy(st.busy);render(st)}catch(e){}
 setTimeout(poll,busy?400:1200)}
async function uploadFiles(list){
 for(const f of list){
  const video=f.type.startsWith('video/')||/\.(mp4|m4v|mov|webm|mkv|avi|wmv)$/i.test(f.name);
  if(!f.type.startsWith('image/')&&!video)continue;
  if(f.size>95*1024*1024){alert(f.name+' is too large to attach (the limit is 95 MB).');continue}
  const chip=el('div','chip up');const im=el(video?'video':'img');im.src=URL.createObjectURL(f);if(video)im.muted=true;chip.appendChild(im);
  const x=el('button',null,'×');chip.appendChild(x);$('chips').appendChild(chip);
  const rec={chip,path:null};attached.push(rec);
  x.onclick=()=>{attached=attached.filter(a=>a!==rec);chip.remove()};
  try{const r=await fetch('/api/upload?name='+encodeURIComponent(f.name||'pasted.png'),{method:'POST',headers:H,body:f});const j=await r.json();
   if(j.path){rec.path=j.path;chip.classList.remove('up')}else throw 0}catch(e){attached=attached.filter(a=>a!==rec);chip.remove()}
 }}
async function send(){
 if(busy){await post('/api/stop');return}
 const t=$('inp').value.trim();const imgs=attached.filter(a=>a.path).map(a=>a.path);
 if(!t&&!imgs.length)return;
 const r=await post('/api/send',{text:t,images:imgs,voice:$('mVoice').checked,speaker:$('mSpk').value});
 if(r.error){alert(r.error);return}
 $('inp').value='';grow();attached=[];$('chips').innerHTML='';lastSig='';
 applyBusy(true);fetch('/api/state',{headers:H}).then(r=>r.json()).then(s=>{render(s);toBottom()})}
function grow(){const i=$('inp');i.style.height='auto';i.style.height=Math.min(i.scrollHeight,200)+'px'}
$('inp').addEventListener('input',grow);
$('inp').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send()}});
$('send').onclick=send;
$('inp').addEventListener('paste',e=>{const fs=[...(e.clipboardData&&e.clipboardData.files||[])].filter(f=>f.type.startsWith('image/'));if(fs.length){e.preventDefault();uploadFiles(fs)}});
const comp=$('composer');
['dragenter','dragover'].forEach(n=>window.addEventListener(n,e=>{e.preventDefault();comp.classList.add('drag')}));
['dragleave','drop'].forEach(n=>window.addEventListener(n,e=>{e.preventDefault();if(n==='drop'||e.relatedTarget===null)comp.classList.remove('drag')}));
window.addEventListener('drop',e=>{if(e.dataTransfer&&e.dataTransfer.files.length)uploadFiles([...e.dataTransfer.files])});
const menu=$('menu');
$('plus').onclick=e=>{e.stopPropagation();const r=$('plus').getBoundingClientRect();menu.style.left=r.left+'px';menu.style.bottom=(innerHeight-r.top+8)+'px';menu.style.display=menu.style.display==='block'?'none':'block'};
addEventListener('click',e=>{if(!menu.contains(e.target))menu.style.display='none'});
$('mUp').onclick=()=>{menu.style.display='none';$('file').click()};
$('file').onchange=e=>{uploadFiles([...e.target.files]);e.target.value=''};
$('mNew').onclick=async()=>{menu.style.display='none';await post('/api/reset');lastSig='';seen=-1;poll_once()};
const setVoice=async v=>{await post('/api/settings',{voice:v,speaker:$('mSpk').value})};
$('mVoice').onchange=e=>setVoice(e.target.checked);$('mSpk').onchange=()=>setVoice($('mVoice').checked);
$('voice').onclick=()=>{const v=!$('mVoice').checked;$('mVoice').checked=v;setVoice(v)};
$('big').onclick=()=>{$('big').style.display='none'};
function poll_once(){fetch('/api/state',{headers:H}).then(r=>r.json()).then(render)}
if(inApp){addEventListener('focus',()=>$('inp').focus());$('inp').focus()}
poll();
</script></body></html>)HTML";
