/* Standalone, read-only diagram. No HTML from the model or its source is trusted. */
const ForwardCanvas = (() => {
  'use strict';
  const W=224, H=96, X=301, Y=169;
  const clip=(v,lo,hi)=>Math.max(lo,Math.min(v,hi));
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const icons={
    io:'M4 5h16v14H4z M8 10h8 M8 14h4',linear:'M4 4h16v16H4z M4 12h16 M12 4v16',
    norm:'M3 12h3l3-8 5 16 3-8h4',attn:'M3 6h5v5H3z M16 3h5v5h-5z M16 16h5v5h-5z M8 9l8-4 M8 9l8 10',
    ffn:'M4 4v16 M12 4v16 M20 4v16 M4 5l8 14 8-14 M4 19l8-14 8 14',
    moe:'M2 9h6v6H2z M16 2h6v5h-6z M16 17h6v5h-6z M8 12h4 M12 4.5v15 M12 4.5h4 M12 19.5h4',
    add:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 8v8 M8 12h8',
    reshape:'M4 9V4h5 M15 4h5v5 M20 15v5h-5 M9 20H4v-5 M8 12h8 M13 9l3 3-3 3',
    cache:'M4 6c0-5 16-5 16 0s-16 5-16 0v12c0 5 16 5 16 0V6 M4 12c0 5 16 5 16 0',
    other:'M12 3l10 9-10 9-10-9z',go:'M6 18L18 6 M7 6h11v11',right:'M9 5l7 7-7 7',left:'M15 5l-7 7 7 7',
    plus:'M5 12h14 M12 5v14',minus:'M5 12h14',fit:'M3 9V4h5 M16 4h5v5 M21 15v5h-5 M8 20H3v-5 M8 9h8v6H8z',
    reset:'M4 6v5h5 M4 11a8 8 0 1 1 1 6',find:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0 M15 15l6 6',
    close:'M6 6l12 12 M18 6L6 18',expand:'M4 9V4h5 M15 4h5v5 M20 15v5h-5 M9 20H4v-5',
    dock:'M3 4h18v16H3z M15 4v16',layers:'M2 8l10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5',
    help:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M9 9a3 3 0 1 1 4 2.8c-1 .4-1 1-1 2.2 M12 17v.1',
    back:'M19 12H5m6-6-6 6 6 6',code:'M7 7l-5 5 5 5 M17 7l5 5-5 5 M14 4l-4 16'
  };
  const colors={io:'#657995',linear:'#256bd8',attn:'#6754ce',ffn:'#05866b',moe:'#be6d11',norm:'#078b99',add:'#bd5985',reshape:'#466da0',cache:'#c37617'};
  const col=n=>colors[n.kind]||'#667b99';
  const icon=(k,z=16)=>'<svg aria-hidden="true" width="'+z+'" height="'+z+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+(icons[k]||icons.other)+'"/></svg>';
  const mark=n=>'<span class="fc-mark" style="--accent:'+col(n)+'">'+icon(n.repeat?'layers':n.kind,19)+'</span>';
  const attr=(act,name)=>' type="button" data-act="'+esc(act)+'" title="'+esc(name)+'" aria-label="'+esc(name)+'"';
  const btn=(act,k,label,text='')=>'<button class="'+(text?'fc-btn':'fc-icon')+'"'+attr(act,label)+'>'+icon(k)+esc(text)+'</button>';
  const box=(x,y)=>({x:Math.round(x*X),y:Math.round(y*Y)});
  // Compact layouts for the two recurrent overview motifs. Other graphs,
  // including arbitrary Python functions, are ranked from def-use dependencies.
  function layout(key,g){
    const pos=new Map(), rank=new Map(), rows=[];
    const compact=key==='model'?{input:[0,0],embed:[1,0],rope:[2,0],layers:[1,1],norm:[0,1],slice:[0,2],head:[1,2]}:
      /^decoder/.test(key)?{input:[0,0],norm1:[1,0],attn:[2,0],add1:[2,1],norm2:[1,1],ffn:[0,1],add2:[0,2]}:null;
    if(compact&&g.nodes.every(n=>Object.prototype.hasOwnProperty.call(compact,n.id))){
      g.nodes.forEach(n=>pos.set(n.id,box(...compact[n.id])));return pos;
    }
    const incoming=new Map(g.nodes.map(n=>[n.id,[]]));
    g.edges.forEach(e=>{if(incoming.has(e.to))incoming.get(e.to).push(e.from);});
    const todo=g.nodes.slice();
    while(todo.length){
      const before=todo.length;
      for(let i=0;i<todo.length;){
        const n=todo[i],src=incoming.get(n.id);
        if(src.every(id=>rank.has(id))){
          rank.set(n.id,Math.max(0,...src.map(id=>rank.get(id)+1)));todo.splice(i,1);
        }else i++;
      }
      if(todo.length===before){rank.set(todo[0].id,rank.size);todo.shift();}
    }
    // Align sinks with the branch they feed, especially K/V cache side inputs.
    const outgoing=new Map(g.nodes.map(n=>[n.id,[]]));
    g.edges.forEach(e=>{if(outgoing.has(e.from))outgoing.get(e.from).push(e.to);});
    g.nodes.forEach(n=>{
      let r=rank.get(n.id),dest=outgoing.get(n.id);
      if(!r&&dest.length===1)r=Math.max(0,(rank.get(dest[0])||1)-1);
      (rows[r]??=[]).push(n);
    });
    rows.forEach((row,r)=>row.forEach((n,i)=>pos.set(n.id,box(i-(row.length-1)/2,r))));
    return pos;
  }
  function bounds(pos){
    let a=Array.from(pos.values()),xs=a.map(p=>p.x),ys=a.map(p=>p.y);
    const x=Math.min(...xs),y=Math.min(...ys);
    return {x,y,w:Math.max(...xs)+W-x,h:Math.max(...ys)+H-y};
  }
  function route(key,e,a,b,bounds,index) {
    const x=a.x+W/2,y=a.y+H/2,u=b.x+W/2,v=b.y+H/2;
    const dx=u-x,dy=v-y,sx=dx>=0?1:-1,sy=dy>=0?1:-1;
    if(key==='model'&&e.from==='rope'&&e.to==='layers'&&dy>H&&dx<-W){
      return ['M'+x+' '+(y+H/2)+' V'+(v-22)+' q0 22 -22 22 H'+(u+W/2+4),x-5,v-41,'end'];
    }
    if(/^decoder/.test(key)&&e.label==='residual'&&Math.abs(dx)>W&&dy>H){
      const turn=(y+v)/2,xx=x+sx*23,uu=u-sx*23;
      return ['M'+xx+' '+(y+H/2)+' V'+(turn-12)+' q0 12 '+(12*sx)+' 12 H'+(uu-sx*12)+' q'+(12*sx)+' 0 '+(12*sx)+' 12 V'+(v-H/2-4), (x+u)/2,turn-6,'middle'];
    }
    if(Math.abs(dy)<H&&Math.abs(dx)>W){
      let l=x+sx*W/2,r=u-sx*(W/2+4),m=(l+r)/2;
      return ['M'+l+' '+y+' C'+m+' '+y+' '+m+' '+v+' '+r+' '+v,m,(y+v)/2-9,'middle'];
    }
    if(Math.abs(dy)>Y*1.4){
      const right=(x+u)/2>bounds.x+bounds.w/2 || ((x===u)&&index%2===0);
      const lane=right?bounds.x+bounds.w+26+(index%4)*15:bounds.x-26-(index%4)*15;
      let t=y+sy*(H/2+20),b0=v-sy*(H/2+20);
      return ['M'+x+' '+(y+sy*H/2)+' V'+t+' H'+lane+' V'+b0+' H'+u+' V'+(v-sy*(H/2+4)),lane+(right?6:-6),(t+b0)/2,right?'start':'end'];
    }
    const l=y+sy*H/2,r=v-sy*(H/2+4),m=(l+r)/2;
    return ['M'+x+' '+l+' C'+x+' '+m+' '+u+' '+m+' '+u+' '+r,(x+u)/2,m+4,'middle'];
  }
  function dims(d,params,symbolic){
    const {B,S,P,K}=params;
    const values={B,S,P,K:K?Math.min(K,S):S,'B*S':B*S,'P+S':P+S};
    return (d?.length?d:['?']).map(x=>!symbolic&&Object.prototype.hasOwnProperty.call(values,x)?values[x]:x).join(' × ');
  }
  let active=null;
  function sync(report){
    const zh=report.lang!=='en', label=zh?'模型架构':'Model graph';
    document.getElementById('tab-btn-forward').textContent=label;
    document.getElementById('open-forward').textContent=zh?'在画布中展开 ↗':'Open graph ↗';
    document.getElementById('fc-heading').innerHTML='<strong>'+esc(report.model)+'</strong><span>Transformers · forward()</span>';
    if(document.body.classList.contains('tab-forward'))open(report);
  }
  function open(report){
    if(active&&active.model===report.forward&&active.lang===report.lang){active.reveal();return;}
    const host=document.getElementById('tab-forward'), zh=report.lang!=='en';
    const t=(cn,en)=>zh?cn:en;
    const data=report.forward||{},graphs=data.graphs||{},src=data.source||{},funcs=src.functions||{};
    const valid=k=>Object.prototype.hasOwnProperty.call(graphs,k)&&graphs[k].nodes?.length;
    const old=active?.model===report.forward?active?.state:null;
    active?.destroy();
    if(!valid(data.root)){
      host.innerHTML='<div class="fc"><section class="fc-empty"><strong>'+t('未找到可解析的前向逻辑','No resolvable forward method')+'</strong><p>'+esc(src.message||data.notice||t('请配置 Transformers 源码目录并重新生成报告。','Set the Transformers source directory and regenerate the report.'))+'</p></section></div>';active=null;return;
    }
    const ctrl=new AbortController(), listen=(elem,type,cb,opts={})=>elem.addEventListener(type,cb,{...opts,signal:ctrl.signal});
    const title=o=>(zh?o.title:(o.titleEn||o.op||o.title))||o.id;
    const desc=o=>(zh?o.desc:o.descEn||o.desc)||'';
    const root=data.root,raw=data.astRoot;
    const state=old||{path:[{key:root}],layer:0,params:{B:1,S:128,P:0,K:0},symbol:false,mode:'prefill',collapsed:false,full:false};
    let {path,params}=state;
    let key,g,pos,bb,selected,selEdge=-1,nodes,view={x:0,y:0,z:1},mapbox,hasFit=false,drag=null,gesture=null;
    const pointers=new Map(),layouts=new Map();
    const byLayer=graphs[root].nodes.find(n=>n.repeat);
    const count=byLayer?.repeat||0;
    const dest=n=>n.childrenByLayer?.[state.layer]||n.child;
    const hasChild=n=>valid(dest(n))||n.choices?.some(valid);
    const layerKey=()=>byLayer&&dest(byLayer);
    const graphName=k=>k===layerKey()?t('第 '+(state.layer+1)+' 层','Layer '+(state.layer+1)):title(graphs[k]);
    const switcher=(options,sel)=>'<div class="fc-grp">'+options.map(([id,label])=>'<button type="button" data-act="'+id+'" aria-pressed="'+(id===sel)+'">'+label+'</button>').join('')+'</div>';
    const field=(k,label,min,max,hint)=>'<label class="fc-kv" title="'+esc(hint)+'">'+label+'<input type="number" data-field="'+k+'" aria-label="'+esc(hint)+'" min="'+min+'" max="'+max+'" value="'+params[k]+'"></label>';
    host.innerHTML='<div class="fc" tabindex="-1">'+
      '<div class="fc-top">'+btn('up','back',t('返回上层','Go up'))+'<nav class="fc-crumbs"></nav><span class="fc-gap"></span>'+
      (valid(raw)&&raw!==root?switcher([['model',t('张量流','Tensors')],['ast',t('源码流','Python')]],'model'):'')+
      btn('find','find',t('搜索节点或函数','Search nodes or functions'),t('搜索','Find'))+
      btn('help','help',t('图例、假设和来源','Legend and source'))+btn('dock','dock',t('切换详情面板','Toggle inspector'))+btn('full','expand',t('全屏 / 退出','Fullscreen / exit'))+'</div>'+
      '<div class="fc-top">'+switcher([['prefill','Prefill'],['decode','Decode']],state.mode)+
      field('B','B',1,65536,t('批量大小','Batch size'))+field('S','S',1,16777216,t('本次输入长度','Current token count'))+
      field('P','P',0,16777216,t('已缓存的历史长度','Past token count'))+
      '<label class="fc-kv">K<select aria-label="logits_to_keep" data-field="K"><option value="0">'+t('全部','All')+'</option><option value="1">'+t('末位','Last')+'</option></select></label>'+
      '<span class="fc-vr"></span>'+switcher([['num',t('数值','Values')],['sym',t('符号','Symbols')]],state.symbol?'sym':'num')+
      '<span class="fc-gap"></span><span class="fc-row fc-level"></span></div>'+
      '<div class="fc-frame"><div class="fc-plane" tabindex="0" role="group" aria-label="'+t('前向计算图','Forward graph')+'">'+
      '<div class="fc-world"><svg class="fc-edges" width="1" height="1"></svg><div class="fc-nodes"></div></div>'+
      '<div class="fc-hint"></div><div class="fc-tools fc-row">'+btn('minus','minus',t('缩小','Zoom out'))+
      '<button class="fc-scale" data-act="scale" title="100%">100%</button>'+btn('plus','plus',t('放大','Zoom in'))+
      '<i class="fc-vr"></i>'+btn('fit','fit',t('适应全图 · 0','Fit · 0'))+btn('reset','reset',t('重新布局','Reset layout'))+'</div>'+
      '<div class="fc-overview"><svg class="fc-map" viewBox="0 0 138 82"></svg></div></div>'+
      '<aside class="fc-dock"></aside></div><div class="fc-strip"></div><div class="fc-palette" hidden></div></div>';
    const $=s=>host.querySelector(s),fc=$('.fc'),plane=$('.fc-plane'),world=$('.fc-world'),buttons=$('.fc-nodes'),
      edges=$('.fc-edges'),dock=$('.fc-dock'),map=$('.fc-map'),popup=$('.fc-palette');
    const action=id=>$('[data-act="'+id+'"]');
    const pressed=(key,val)=>action(key)?.setAttribute('aria-pressed',String(val));
    const value=(shape,sym=state.symbol)=>dims(shape,params,sym);
    const notice=()=>data.maxPos&&params.S+params.P>data.maxPos?t('超出模型标称上下文','Exceeds configured context'):null;
    function controls(){
      for(const k of ['B','S','P','K']){
        const f=$('[data-field='+k+']'); f.value=String(params[k]);f.disabled=k==='S'&&state.mode==='decode';
      }
      for(const id of ['prefill','decode'])pressed(id,state.mode===id);
      pressed('num',!state.symbol);pressed('sym',state.symbol);
      const ast=key.startsWith('ast_');
      pressed('model',!ast);pressed('ast',ast);
      action('up').disabled=path.length<2;
      const nav=$('.fc-crumbs');
      nav.innerHTML=path.map((p,i)=>(i?icon('right',12):'')+'<button'+attr('crumb:'+i,graphName(p.key))+'>'+esc(graphName(p.key))+'</button>').join('');
      nav.scrollLeft=nav.scrollWidth;
      $('.fc-level').innerHTML=!count||ast?'':btn('prev','left',t('上一层','Previous layer'))+
       '<label class="fc-kv">'+t('解码层','Layer')+'<input aria-label="Layer" data-field="layer" type="number" min="1" max="'+count+'" value="'+(state.layer+1)+'"> / '+count+'</label>'+btn('next','right',t('下一层','Next layer'))+btn('enterLayer','layers',t('查看此层','Open layer'));
      if(count&&!ast){action('prev').disabled=!state.layer;action('next').disabled=state.layer===count-1;}
      const status=ast?t('源码静态依赖','Static AST'):data.mode==='source+config'?t('源码定位 · 配置推导','Source + inferred shapes'):t('仅配置推导','Config only');
      $('.fc-strip').innerHTML='<span class="fc-good '+(!src.file||notice()?'fc-warn':'')+'">'+esc(status)+'</span><span class="fc-vr"></span>'+
        '<span>'+esc([src.file,src.version].filter(Boolean).join(' · ')||'config.json')+'</span><span class="fc-gap"></span>'+
        '<span class="fc-aside">'+esc(notice()||t('B 批量 · S 当前长度 · P 历史长度 · K 输出位置数','B batch · S current · P past · K output positions'))+'</span>';
      $('.fc-hint').textContent=t('滚轮缩放 · 拖动画布或节点 · 双击展开','Scroll to zoom · Drag to move · Double-click to expand');
      fc.classList.toggle('fc-collapsed',state.collapsed);fc.classList.toggle('fc-full',state.full);
      fc.classList.toggle('fc-ast',ast);
    }
    function drawNodes(){
      buttons.innerHTML=g.nodes.map(n=>{
        const p=pos.get(n.id),s=key.startsWith('ast_')?'L'+n.line+(n.end>n.line?' – '+n.end:''):value(n.shape);
        const label=title(n)+(n.repeat?' × '+n.repeat:'');
        return '<div class="fc-node" data-node="'+esc(n.id)+'" role="group" tabindex="0" aria-label="'+esc(label+' · '+s)+'" style="width:'+W+'px;height:'+H+'px;left:'+p.x+'px;top:'+p.y+'px">'+
          '<div class="fc-row">'+mark(n)+'<div style="flex:1;min-width:0"><span class="fc-title" title="'+esc(label)+'">'+esc(label)+'</span><span class="fc-op" title="'+esc(n.op)+'">'+esc(n.op)+'</span></div>'+
          (hasChild(n)?'<button class="fc-go"'+attr('child:'+n.id,t('展开','Open')+' '+title(n))+'>'+icon('go',15)+'</button>':'')+
          '</div><div class="fc-shape" title="'+esc(s)+'">'+esc(s)+'</div></div>';
      }).join('');
      drawEdges();
    }
    function drawEdges(){
      bb=bounds(pos);
      let markup='<defs>'+['base','hot'].map((k,i)=>'<marker id="fc-'+k+'" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto-start-reverse"><path d="M1 1L9 5 1 9Z" fill="var(--'+(i?'blue':'wire')+')"/></marker>').join('')+'</defs>';
      const adj=new Set();
      g.edges.forEach((e,i)=>{
        const a=pos.get(e.from),b=pos.get(e.to);if(!a||!b)return;
        const on=selEdge!==-1?i===selEdge:(e.from===selected||e.to===selected);
        if(on){adj.add(e.from);adj.add(e.to);}
        const [d,x,y,anchor]=route(key,e,a,b,bb,i),s=value(e.shape||nodes.get(e.from).shape);
        const horiz=Math.abs(b.y-a.y)<H;
        const label=horiz?e.label.length<=10?e.label:'':e.label.length<=22?e.label:e.label.slice(0,20)+'…';
        let text='';
        if((on||g.edges.length<14)&&label){
          text='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="fc-wiretext">'+esc(label)+'</text>';
        }
        markup+='<g data-wire="'+i+'" class="fc-edge'+(on?' fc-on':'')+'"><title>'+esc(e.label+'  ['+s+']')+'</title><path d="'+d+'" marker-end="url(#fc-'+(on?'hot':'base')+')"/><path class="fc-hit" d="'+d+'"/>'+text+'</g>';
      });
      edges.innerHTML=markup;
      buttons.querySelectorAll('[data-node]').forEach(b=>{
        b.classList.toggle('fc-active',b.dataset.node===selected);
        b.classList.toggle('fc-adj',adj.has(b.dataset.node));
      });
      mini();
    }
    function mini(){
      if(!bb)return;
      const sc=Math.min(122/bb.w,68/bb.h),tx=69-(bb.x+bb.w/2)*sc,ty=41-(bb.y+bb.h/2)*sc;
      mapbox={sc,tx,ty};
      map.innerHTML=Array.from(pos,([id,p])=>'<rect x="'+(tx+p.x*sc)+'" y="'+(ty+p.y*sc)+'" rx="2" width="'+W*sc+'" height="'+H*sc+'" fill="'+(id===selected?'var(--blue)':col(nodes.get(id)))+'" opacity="'+(id===selected?1:.44)+'"/>').join('')+
        '<rect x="'+(tx-view.x*sc/view.z)+'" y="'+(ty-view.y*sc/view.z)+'" width="'+plane.clientWidth*sc/view.z+'" height="'+plane.clientHeight*sc/view.z+'" rx="2" stroke="var(--blue)" fill="var(--blue)" fill-opacity=".06"/>';
    }
    function transform(){
      const {x,y,z}=view;world.style.transform='translate('+x+'px,'+y+'px) scale('+z+')';
      plane.style.backgroundPosition=x+'px '+y+'px';
      const step=20*z*(z<.40?4:z<.75?2:1);
      plane.style.backgroundSize=step+'px '+step+'px';
      $('.fc-scale').textContent=Math.round(z*100)+'%';mini();
    }
    function fit(all=false){
      const w=plane.clientWidth,h=plane.clientHeight;
      if(!bb||!w||!h)return;
      const scale=Math.min((w-70)/(bb.w+25),(h-116)/bb.h);
      const z=clip(scale,all ? .035 : Math.max(.55,Math.min(.78,(w-38)/Math.min(2*X+W,bb.w))),1.18);
      view={x:(w-bb.w*z)/2-bb.x*z,y:Math.max(49,(h-bb.h*z)/2-12)-bb.y*z,z};
      hasFit=true;transform();
    }
    function zoom(amount,x=plane.clientWidth/2,y=plane.clientHeight/2){
      const z=clip(view.z*amount,.035,3);
      view={x:x-(x-view.x)*z/view.z,y:y-(y-view.y)*z/view.z,z};transform();
    }
    function center(id,force=false){
      const p=pos.get(id);if(!p)return;
      const w=plane.clientWidth,h=plane.clientHeight;
      const x=p.x*view.z+view.x,y=p.y*view.z+view.y;
      if(!force&&x>6&&y>38&&x+W*view.z<w-6&&y+H*view.z<h-60)return;
      if(view.z<.7)view.z=.9;
      view.x=w/2-(p.x+W/2)*view.z;view.y=h/2-(p.y+H/2)*view.z;transform();
    }
    function codeHTML(n,full=false){
      const fn=funcs[n.fn];if(!fn||!n.line)return '';
      const lines=fn.code.split('\n'),init=n.line-fn.line,stop=(n.end||n.line)-fn.line;
      if(init<0||init>=lines.length)return '';
      const from=full?0:Math.max(0,init-2),to=full?lines.length:Math.min(lines.length,stop+3);
      const text=lines.slice(from,to);
      const trim=full?0:Math.min(...text.filter(l=>l.trim()).map(l=>l.search(/\S/)),100);
      return '<pre class="fc-code">'+text.map((line,i)=>{
        const j=i+from;
        return '<span'+(j>=init&&j<=stop?' class="is-line"':'')+'><i>'+(fn.line+j)+'</i>'+esc(line.slice(trim))+'</span>';
      }).join('')+'</pre>';
    }
    function linkTo(n){
      if(!src.url||!/^https:\/\/github\.com\/huggingface\/transformers\/blob\//.test(src.url))return '';
      const href=src.url+'#L'+n.line+(n.end>n.line?'-L'+n.end:'');
      return '<a href="'+esc(href)+'" rel="noopener noreferrer" target="_blank">GitHub ↗</a>';
    }
    // A single Python expression can contain several tensor operations. Show all
    // matching transitions, and retain the selected decoder layer on the way back.
    function tensorMatches(n){
      if(!key.startsWith('ast_')||root===raw||n.id==='args')return [];
      const results=[],visited=new Set(),stack=[[{key:root}]];
      while(stack.length){
        const chain=stack.shift(),k=chain[chain.length-1].key;
        if(visited.has(k)||!valid(k))continue;
        visited.add(k);
        for(const step of graphs[k].nodes){
          const kid=dest(step);
          if(valid(kid))stack.push([...chain.slice(0,-1),{key:k,id:step.id},{key:kid}]);
          if(step.fn===n.fn&&step.line===n.line)results.push({chain,step});
        }
      }
      return results;
    }
    function inspect(keep=false){
      const n=nodes.get(selected);
      if(!n)return;
      const oldY=keep?dock.scrollTop:0;
      const child=dest(n),code=codeHTML(n);
      function flow(e,input){
        const next=nodes.get(input?e.from:e.to),shape=e.shape||nodes.get(e.from).shape;
        return '<button class="fc-flow"'+attr('node:'+next.id,e.label+' · '+value(shape))+'>'+
          icon(input?'left':'right',13)+'<span class="fc-ell">'+esc(title(next))+'<br><small>'+esc(e.label)+'</small></span><b>'+esc(value(shape))+'</b></button>';
      }
      const incoming=g.edges.filter(e=>e.to===n.id),outgoing=g.edges.filter(e=>e.from===n.id);
      const tensorOps=tensorMatches(n);
      const transitions=tensorOps.length?
        '<div class="fc-sub">'+t('该语句对应的张量操作','Matching tensor operations')+'</div>'+
        tensorOps.map(({step},i)=>'<button class="fc-flow fc-op-link"'+attr('tensor:'+i,step.op)+'>'+icon('go',13)+'<span class="fc-ell">'+esc(title(step))+'</span><b>'+esc(value(step.shape))+'</b></button>').join(''):'';
      const selectedWire=g.edges[selEdge];
      const wire=selectedWire?'<section><div class="fc-sub">'+t('已选连线','Selected edge')+'</div><b>'+esc(selectedWire.label)+'</b> · '+esc(value(selectedWire.shape||nodes.get(selectedWire.from).shape))+
      '<p>'+esc(title(nodes.get(selectedWire.from))+' → '+title(nodes.get(selectedWire.to)))+'</p></section>':'';
      dock.innerHTML=wire+'<section><div class="fc-row">'+mark(n)+'<div style="flex:1;min-width:0"><div class="fc-title">'+esc(title(n))+'</div><div class="fc-op">'+esc(n.op)+'</div></div>'+
        (n.repeat?'<span class="fc-badge">× '+esc(n.repeat)+'</span>':'')+'</div>'+
        '<p>'+esc(desc(n))+'</p>'+
        (n.choices?'<div class="fc-sub">'+t('此处可能调用','Possible calls')+'</div>'+options(n):'')+
        (valid(child)?'<button class="fc-primary"'+attr('child:'+n.id,t('查看计算过程','Inspect subgraph'))+'>'+t('展开','Open')+' · '+esc(graphName(child))+icon('go',15)+'</button>':'')+'</section>'+
        '<section>'+(incoming.length?'<div class="fc-sub">'+t('输入来自','Inputs from')+'</div>'+incoming.map(e=>flow(e,true)).join(''):'')+
        (transitions||('<div class="fc-sub">'+t('输出形状','Output shape')+'</div><div class="fc-op" style="color:var(--blue);font-size:13px;font-weight:600">'+esc(value(n.shape))+'</div>'+
        (value(n.shape,!state.symbol)!==value(n.shape)?'<div class="fc-op">'+esc(value(n.shape,!state.symbol))+'</div>':'')))+
        (outgoing.length?'<div class="fc-sub">'+t('传给','Outputs to')+'</div>'+outgoing.map(e=>flow(e,false)).join(''):'')+'</section>'+
        (code?'<section><div class="fc-split"><div class="fc-sub" style="margin:0">'+t('源码定位','Source')+' · L'+n.line+'</div>'+linkTo(n)+'</div>'+
         '<div class="fc-op">'+esc(n.fn+(/^[A-Z]/.test(n.fn)&&!n.fn.includes('.')?'.forward':''))+'</div>'+code+
         '<div class="fc-split"><button class="fc-source" data-act="code">'+t('查看完整函数','View function')+' ↗</button>'+
         (valid('ast_'+n.fn.replaceAll('.','_'))&&!key.startsWith('ast_')?'<button class="fc-source" data-act="rawnode">'+t('定位到源码流','Show in AST')+' →</button>':'')+'</div></section>':
         '<section><div class="fc-sub">'+t('推导说明','Derivation')+'</div><p>'+esc(src.message||t('这是形状推导节点，未定位到独立的源码语句。','No exact source statement available.'))+'</p></section>')+
         '<section><div class="fc-sub">'+esc(title(g))+'</div><p>'+esc(desc(g))+'</p><p>'+esc(data.notice)+'</p></section>';
      dock.scrollTop=oldY;
    }
    function select(id,move=false,edge=-1){
      if(!nodes.has(id))return;
      selEdge=edge;selected=id;path[path.length-1].id=id;
      drawEdges();inspect();if(move)center(id);
    }
    function show(id){
      key=path[path.length-1].key;g=graphs[key];nodes=new Map(g.nodes.map(n=>[n.id,n]));
      pos=layouts.get(key)||layout(key,g);layouts.set(key,pos);selEdge=-1;
      const preferred=id||path[path.length-1].id||({model:'layers',attention:'q_proj',router:'topk',ffn:'gate',attention_core:'scores'})[key]||(/^decoder/.test(key)?'attn':null);
      selected=nodes.has(preferred)?preferred:g.nodes[0].id;
      path[path.length-1].id=selected;state.path=path;
      controls();drawNodes();inspect();fit();
      if(id||pos.get(selected).y*view.z+view.y>plane.clientHeight-45||
         pos.get(selected).x*view.z+view.x+W*view.z<0||pos.get(selected).x*view.z+view.x>plane.clientWidth)center(selected);
    }
    function options(n){
      return n.choices.filter(valid).map(k=>'<button class="fc-flow"'+attr('choice:'+k,graphName(k))+'>'+icon('code')+'<span class="fc-ell">'+esc(graphName(k))+'</span>'+icon('go')+'</button>').join('');
    }
    function descend(id,choice){
      const n=nodes.get(id);if(!n)return;
      if(n.choices&&!choice){
        select(id);
        modal('<div class="fc-row"><strong>'+t('选择要展开的函数','Choose a function')+'</strong><span class="fc-gap"></span>'+btn('close','close',t('关闭','Close'))+'</div><div class="fc-doc">'+esc(n.desc)+options(n)+'</div>');
        return;
      }
      const kid=choice||dest(n);if(!valid(kid))return;
      path[path.length-1].id=id;
      const dup=path.findIndex(p=>p.key===kid);
      if(dup>=0)path=path.slice(0,dup+1);else path.push({key:kid});
      show();
    }
    function layerChange(i){
      const before=layerKey();
      state.layer=clip(i,0,count-1);
      if(path.length===1||key.startsWith('ast_')||before!==layerKey()){
        path=[{key:root,id:byLayer.id},{key:layerKey()}]; show();
      }else{controls();inspect(true);}
    }
    function modal(content,wide=false){
      popup.innerHTML='<div class="fc-pop'+(wide?' fc-wide':'')+'" role="dialog" aria-modal="true">'+content+'</div>';
      popup.hidden=false;popup.querySelector('input,button')?.focus();
    }
    function close(){popup.hidden=true;popup.innerHTML='';plane.focus({preventScroll:true});}
    function sourceModal(){
      const n=nodes.get(selected);if(!n?.line)return;
      modal('<div class="fc-row">'+icon('code')+'<strong class="fc-ell">'+esc(src.file+'  /  '+n.fn)+'</strong><span class="fc-gap"></span>'+linkTo(n)+btn('close','close',t('关闭','Close'))+'</div>'+codeHTML(n,true),true);
      const line=popup.querySelector('.is-line'),pre=popup.querySelector('pre');
      if(line&&pre)pre.scrollTop=line.offsetTop-pre.offsetTop-pre.clientHeight*.3;
    }
    function help(){
      modal('<div class="fc-row">'+icon('help')+'<strong>'+t('阅读画布','Reading the graph')+'</strong><span class="fc-gap"></span>'+btn('close','close',t('关闭','Close'))+'</div>'+
        '<div class="fc-doc">'+
        '<b>'+t('形状与推导范围','Shapes and scope')+'</b><p>'+esc(data.notice)+'</p>'+
        '<p>'+t('B 是批量，S 是这一步输入的 token 数，P 是调用前的缓存长度，K 是保留 logits 的位置数。Tₑ 由路由结果决定，? 表示无法确定。这里展示逻辑张量，不等于单卡分片或实际显存分配。','B = batch. S = current tokens. P = cached tokens. K = retained logits positions. Tₑ depends on routing. ? is unknown. Shapes are logical, before device sharding.')+'</p>'+
        '<p>'+t('蓝色箭头标出所选节点的输入与输出。双击节点或点右上箭头展开。点连线检查张量，点面包屑返回上层。按 / 搜索，按 0 适应全图，按 Esc 返回。','Blue edges highlight direct dependencies. Double-click or use the arrow to open a module. Click an edge for tensor details. / searches, 0 fits, Esc goes back.')+'</p>'+
        '<p>'+t('源码流按 Python 的读写关系连线，包含可能互斥的分支。不会实际运行模型。静态分析可能遗漏动态分发、跨文件调用和就地修改。','Python view shows static def-use links, including alternate branches. Dynamic dispatch, cross-file calls and mutations may be unresolved.')+'</p>'+
        '<br><b>Hugging Face Transformers</b><p>'+esc([src.origin,src.version,src.file].filter(Boolean).join(' · '))+'</p><p>'+esc(src.message||'')+'</p>'+
        '<pre>'+esc(src.notice||'')+'</pre>'+(src.license_url&&/^https:\/\/(www.apache.org|github.com)\//.test(src.license_url)?'<a target="_blank" rel="noopener noreferrer" href="'+esc(src.license_url)+'">License ↗</a>':'')+'</div>');
    }
    let matches=[];
    function search(query=''){
      const queryKey=query.trim().toLowerCase(),all=[],seen=new Set(),queue=[[{key:root}]];
      if(valid(raw))queue.push([{key:raw}]);
      for(const k of Object.keys(graphs))if(k.startsWith('ast_')&&k!==raw)queue.push([{key:k}]);
      while(queue.length){
        const chain=queue.shift(),last=chain[chain.length-1].key;
        if(seen.has(last)||!valid(last))continue;seen.add(last);
        for(const n of graphs[last].nodes){
          const kid=dest(n);
          if(valid(kid)&&!seen.has(kid))queue.push([...chain.slice(0,-1),{key:last,id:n.id},{key:kid}]);
          const a=[n.title,n.op,n.id].join(' ').toLowerCase();
          const b=[n.fn,graphs[last].title,n.desc].join(' ').toLowerCase();
          if((queryKey&&(a.includes(queryKey)||b.includes(queryKey)))||(!queryKey&&hasChild(n))){
            all.push({chain,n,group:last,score:(a.includes(queryKey)?0:4)+(last.startsWith('ast_')?2:0)+(last===key?0:1)});
          }
        }
      }
      matches=all.sort((a,b)=>a.score-b.score).slice(0,55);
      $('.fc-results').innerHTML=matches.map(({n,group},i)=>'<button class="fc-match fc-row" data-act="match:'+i+'">'+mark(n)+'<div style="min-width:0;flex:1"><strong class="fc-ell">'+esc(title(n))+'</strong><span class="fc-op">'+esc(graphName(group)+' · '+n.op+(n.line?' · L'+n.line:''))+'</span></div>'+icon('right',14)+'</button>').join('')||'<p style="padding:12px">'+t('没有匹配的节点','No matching nodes')+'</p>';
    }
    function find(){
      modal('<div class="fc-row">'+icon('find')+'<input aria-label="Search" placeholder="'+t('搜索节点、变量或函数，如 q_proj','Find nodes, values, functions…')+'">'+btn('close','close',t('关闭','Close'))+'</div><div class="fc-results"></div>');
      search();popup.querySelector('input').oninput=e=>search(e.target.value);
    }
    function updateValues(){controls();drawNodes();inspect(true);}
    function go(act,arg){
      switch(act){
        case 'up': if(path.length>1){path.pop();show();}break;
        case 'crumb': path=path.slice(0,Number(arg)+1);show();break;
        case 'child': descend(arg);break;
        case 'choice':
          if(nodes.get(selected)?.choices?.includes(arg)){
            if(!popup.hidden)close();descend(selected,arg);
          }
          break;
        case 'node': select(arg,true);break;
        case 'enterLayer': path=[{key:root,id:byLayer.id},{key:layerKey()}];show();break;
        case 'prev': case 'next': layerChange(state.layer+(act==='next'?1:-1));break;
        case 'model': case 'ast': path=[{key:act==='model'?root:raw}];show();break;
        case 'tensor': {
          const item=tensorMatches(nodes.get(selected))[arg];
          if(item){path=item.chain;show(item.step.id);}
          break;
        }
        case 'rawnode': {
          const n=nodes.get(selected),k='ast_'+n.fn.replaceAll('.','_');
          if(!valid(k))break;
          const srcNode=graphs[k].nodes.find(s=>s.line<=n.line&&s.end>=n.line);
          path.push({key:k});show(srcNode?.id);break;
        }
        case 'find':find();break;
        case 'help':help();break;
        case 'code':sourceModal();break;
        case 'close':close();break;
        case 'match': {
          const item=matches[arg];if(!item)break;
          path=item.chain.map(p=>({...p}));close();show(item.n.id);break;
        }
        case 'dock':state.collapsed=!state.collapsed;controls();fit();break;
        case 'full':state.full=!state.full;controls();fit();break;
        case 'plus':zoom(1.2);break;
        case 'minus':zoom(1/1.2);break;
        case 'fit':fit(true);break;
        case 'scale':zoom(1/view.z);break;
        case 'reset':layouts.delete(key);show();break;
        case 'prefill':case 'decode':
          if(state.mode===act)break;
          if(act==='decode'){
            state.prompt={S:params.S,P:params.P};
            params.P=clip(params.S+params.P,0,16777216);params.S=1;
          }else{Object.assign(params,state.prompt||{P:0,S:128});}
          state.mode=act;updateValues();break;
        case 'num':case 'sym':state.symbol=act==='sym';updateValues();break;
      }
    }
    listen(fc,'click',e=>{
      if(e.target===popup){close();return;}
      const el=e.target.closest('[data-act]');
      if(el&&!el.disabled)go(...el.dataset.act.split(':'));
    });
    listen(fc,'change',e=>{
      const f=e.target,k=f.dataset.field;if(!k)return;
      const v=f.value===''?NaN:Math.trunc(Number(f.value));
      if(!Number.isFinite(v)){controls();return;}
      if(k==='layer'){layerChange(v-1);return;}
      params[k]=k==='K'?(v?1:0):clip(v,+f.min,+f.max);
      updateValues();
    });
    listen(plane,'wheel',e=>{
      e.preventDefault();
      const r=plane.getBoundingClientRect();
      const d=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?r.height:1);
      zoom(Math.exp(-clip(d*(e.ctrlKey ? .009 : .0016),-.55,.55)),e.clientX-r.left,e.clientY-r.top);
    },{passive:false});
    const point=e=>({x:e.clientX,y:e.clientY});
    function pinch(){
      const [a,b]=Array.from(pointers.values()),r=plane.getBoundingClientRect();
      return {x:(a.x+b.x)/2-r.left,y:(a.y+b.y)/2-r.top,d:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y))};
    }
    listen(plane,'pointerdown',e=>{
      if(e.button>1||e.target.closest('button,.fc-tools,.fc-overview'))return;
      const el=e.target.closest('[data-node]'),wire=e.target.closest('[data-wire]');
      pointers.set(e.pointerId,point(e));plane.setPointerCapture(e.pointerId);
      if(pointers.size>1){gesture=pinch();drag=null;return;}
      const id=e.button===0?el?.dataset.node:null;
      drag={...point(e),el,id,edge:wire?+wire.dataset.wire:-1,start:{...(id?pos.get(id):view)},moved:false};
    });
    listen(plane,'pointermove',e=>{
      if(!pointers.has(e.pointerId))return;
      pointers.set(e.pointerId,point(e));
      if(gesture&&pointers.size>=2){
        const p=pinch();
        view.x+=p.x-gesture.x;view.y+=p.y-gesture.y;
        zoom(p.d/gesture.d,p.x,p.y);gesture=p;return;
      }
      if(!drag)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(!drag.moved&&Math.hypot(dx,dy)<4)return;
      drag.moved=true;plane.classList.add('fc-grabbing');
      if(drag.id){
        const p={x:drag.start.x+dx/view.z,y:drag.start.y+dy/view.z};
        pos.set(drag.id,p);drag.el.style.left=p.x+'px';drag.el.style.top=p.y+'px';drawEdges();
      }else{view.x=drag.start.x+dx;view.y=drag.start.y+dy;transform();}
    });
    let tap=null;
    function release(e){
      if(!pointers.delete(e.pointerId))return;
      if(pointers.size<2)gesture=null;
      plane.classList.remove('fc-grabbing');
      const d=drag;drag=null;
      if(e.type!=='pointerup'||!d||d.moved||e.button!==0){tap=null;return;}
      if(d.id){
        if(tap&&tap.id===d.id&&tap.key===key&&e.timeStamp-tap.time<400){
          tap=null;descend(d.id);
        }else{tap={id:d.id,key,time:e.timeStamp};select(d.id);}
      }else if(d.edge>=0){
        tap=null;select(g.edges[d.edge].to,false,d.edge);
      }else tap=null;
    }
    for(const evt of ['pointerup','pointercancel','lostpointercapture'])listen(plane,evt,release);
    function moveMap(e){
      const r=map.getBoundingClientRect(),{sc,tx,ty}=mapbox;
      view.x=plane.clientWidth/2-((e.clientX-r.left)*138/r.width-tx)*view.z/sc;
      view.y=plane.clientHeight/2-((e.clientY-r.top)*82/r.height-ty)*view.z/sc;transform();
    }
    listen(map,'pointerdown',e=>{map.setPointerCapture(e.pointerId);moveMap(e);});
    listen(map,'pointermove',e=>{if(map.hasPointerCapture(e.pointerId))moveMap(e);});
    listen(document,'keydown',e=>{
      if(!document.body.classList.contains('tab-forward')||e.ctrlKey||e.metaKey||e.altKey)return;
      if(!popup.hidden){
        if(e.key==='Escape'){e.preventDefault();close();}
        else if(e.key==='Enter'&&e.target.matches('input')&&matches.length){e.preventDefault();go('match',0);}
        return;
      }
      if(e.target.closest('input,select,textarea,[contenteditable]'))return;
      if(e.key==='Enter'&&e.target.dataset?.node){
        e.preventDefault();const id=e.target.dataset.node;select(id);descend(id);return;
      }
      const op=({'/':'find','0':'fit','+':'plus','=':'plus','-':'minus','Escape':state.full?'full':'up'})[e.key];
      if(op){e.preventDefault();go(op);}
    });
    const observer=typeof ResizeObserver==='undefined'?null:new ResizeObserver(()=>{
      if(!hasFit&&plane.clientWidth)fit();else mini();
    });
    active={model:report.forward,lang:report.lang,state,
      reveal(){if(!hasFit&&plane.clientWidth)fit();},
      destroy(){ctrl.abort();observer?.disconnect();}
    };
    show();observer?.observe(plane);
  }
  return {open,sync};
})();
