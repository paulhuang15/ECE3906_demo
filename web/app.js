'use strict';
const $ = id => document.getElementById(id);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const label = name => ({loaded:'带载', no_load:'空载'}[name] || '未提供');
const pct = value => Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : '—';
const num = (value, digits=3) => Number.isFinite(value) ? value.toFixed(digits) : '未测量';
const splitName = value => ({test:'Motor A · 保留测试',transfer_test:'Motor B · 跨电机测试',validation:'Motor A · 验证集',train:'Motor A · 训练集',imported:'导入记录 · 未计入独立测试'}[value] || value);
const backendName = value => ({ti_float_pc:'TI 浮点 · PC',ti_quant_pc:'TI 量化 · PC',ti_npu_board:'F28P55 NPU · 开发板',current_threshold:'平均电流阈值规则'}[value] || value);
const stageNames = {A1:'TI 内置网络重新训练',A2:'TINPU 量化与导出',A3:'F28P55 NPU 目标编译',A4:'量化模型接入网页',A5:'独立评价与传统基线',A6:'统一输入与结果核对',A7:'启动与可重复构建',B1:'板端固定向量核对',B2:'板端耗时与资源实测',B3:'真实夹物数据与标签',B4:'事件评价与传统对照',B5:'保护闭环与最终验收'};
const statusNames = {passed:'已通过',failed:'未通过',blocked:'受阻',running:'运行中',not_started:'未开始',not_verified:'待验证',not_measured:'未测量',stale:'已失效',partial:'部分完成'};
const state = {records:[], imported:[], record:null, manifest:null, report:null, deployment:null, backendInfo:null, backend:'', index:0, playing:false,lastFrame:0,playPosition:0,request:0,lastEnd:-1,response:null};
const upload = {filename:'',content_base64:'',preview:null,busy:false,request:0};
const windowSize = () => Number(state.manifest?.window_samples || 128);
const strideSize = () => Number(state.manifest?.stride_samples || 10);
const sampleRate = () => Number(state.manifest?.sample_rate_hz || 100);
const allRecords = () => [...state.imported, ...state.records];

async function fetchJSON(url, options={}) {
  const response = await fetch(url, {...options, cache:'no-store'});
  let data;
  try { data = await response.json(); } catch (_) { throw new Error(`服务未返回有效数据 (${response.status})`); }
  if (!response.ok) throw new Error(data.error || data.message || `请求失败 (${response.status})`);
  return data;
}
const post = (url, data) => fetchJSON(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
function showGlobalError(message) { $('global-error').textContent=message; $('global-error').hidden=!message; }
function setTab(name) {
  if (name !== 'replay') stop();
  for (const tab of ['replay','report','deployment']) {
    $(`${tab}-view`).hidden = name !== tab;
    $(`${tab}-tab`).classList.toggle('active', name === tab);
    if (name === tab) $(`${tab}-tab`).setAttribute('aria-current','page'); else $(`${tab}-tab`).removeAttribute('aria-current');
  }
  if (name === 'replay') requestAnimationFrame(draw);
  if (name === 'report' && state.manifest) refreshReport();
  if (name === 'deployment' && state.manifest) refreshDeployment();
}
function renderBackends() {
  const backends=state.backendInfo.backends;
  $('inference-backend').innerHTML=backends.map(b=>`<option value="${escapeHTML(b.id)}" ${b.available?'':'disabled'}>${escapeHTML(b.label || backendName(b.id))}${b.available?'':' · 不可用'}</option>`).join('');
  state.backend=state.backendInfo.default_backend || backends.find(b=>b.available)?.id || '';
  $('inference-backend').value=state.backend;
  $('play').disabled=!state.backend;
  updateBackendNote();
}
function updateBackendNote() {
  const entry=state.backendInfo.backends.find(b=>b.id===state.backend);
  $('backend-note').textContent=entry ? `${entry.execution_location || 'PC'} · ${entry.runtime || '本机参考执行'}。${state.backend==='ti_quant_pc'?'实际执行当前 TI 量化模型。':'当前为浮点模型结果。'}开发板输出尚未接入。` : '当前没有可用推理后端；请查看 TI 流程与部署状态。';
  $('import-backend-caption').textContent=`使用当前后端：${backendName(state.backend) || '不可用'}`;
}
function renderList() {
  const split=$('split-filter').value, cls=$('class-filter').value;
  const records=allRecords().filter(r=>(split==='all'||r.split===split)&&(cls==='all'||r.class_name===cls));
  $('list-count').textContent=`${records.length} 条记录`;
  const fragment=document.createDocumentFragment();
  for (const record of records) {
    const button=document.createElement('button');
    button.className=`trial-item ${state.record?.id===record.id?'selected':''}`;
    button.setAttribute('aria-pressed',String(state.record?.id===record.id));
    button.innerHTML=`<span class="trial-row"><span>${escapeHTML(record.split==='imported'?(record.title||record.filename||record.run_id):`${record.motor_id||record.motor} · ${record.pwm}% PWM`)}</span><span class="trial-tag">${record.split==='imported'?'新数据':label(record.class_name)}</span></span><small>${escapeHTML(record.run_id||record.id)}</small>`;
    button.addEventListener('click',()=>selectRecord(record)); fragment.append(button);
  }
  if (!records.length) { const p=document.createElement('p');p.className='muted';p.textContent='当前筛选下没有记录。';fragment.append(p); }
  $('trial-list').replaceChildren(fragment);
}
function selectRecord(record) {
  stop(); state.record=record;state.index=0;state.playPosition=0;state.request++;state.lastEnd=-1;state.response=null;
  $('trial-split').textContent=splitName(record.split);
  $('trial-title').textContent=record.split==='imported'?(record.title||record.filename||record.run_id):`${record.motor_id||record.motor} · ${record.pwm}% PWM · ${label(record.class_name)}`;
  $('trial-details').textContent=`${record.run_id||record.id} · ${record.current_A.length} 点 · ${sampleRate()} Hz${record.load_kg!==undefined?` · 挂载 ${record.load_kg} kg`:''}`;
  $('truth').textContent=label(record.class_name);
  $('truth-detail').textContent=record.split==='imported'?'无真值标签，不计算准确率':`${record.class_name} · 仅用于评价`;
  $('seek').max=String(record.current_A.length-1);$('seek').value='0';
  $('voltage-legend').hidden=!Array.isArray(record.voltage_V);
  renderList();updateFrame();
}
function stop() { state.playing=false;$('play').textContent='播放实验'; }
function play() {
  if (state.playing) return stop();
  if (!state.record) return;
  if (state.index>=state.record.current_A.length-1) {state.index=0;state.playPosition=0;state.lastEnd=-1;state.request++;}
  state.playing=true;state.lastFrame=performance.now();$('play').textContent='暂停回放';requestAnimationFrame(tick);
}
function tick(now) {
  if (!state.playing) return;
  state.playPosition=Math.min(state.record.current_A.length-1,state.playPosition+(now-state.lastFrame)/1000*sampleRate()*Number($('speed').value));
  state.lastFrame=now;const index=Math.floor(state.playPosition);
  if(index!==state.index){state.index=index;updateFrame();}
  if(state.index>=state.record.current_A.length-1)stop();else requestAnimationFrame(tick);
}
function waiting() {
  $('prediction').textContent='收集数据中';$('prediction').className='';$('score').textContent='—';
  $('prediction-detail').textContent=`已有 ${state.index+1} / ${windowSize()} 点`;
  $('nn-inline').textContent='—';$('nn-bar').style.width='0';$('class-scores').textContent='空载 — · 带载 —';
  $('baseline-inline').textContent='—';$('baseline-detail').textContent='阈值只由验证集选择';
  $('inference-status').textContent='完整历史窗口后才执行推理';
  $('inference-provenance').textContent='仅当前及过去的电流进入模型；电压和真实标签不作为输入。';
  $('timing-note').textContent='PC 推理、请求往返与板端耗时分别记录。';
}
function updateFrame() {
  if(!state.record)return;
  const times=state.record.time_s, now=times[state.index], duration=times[times.length-1];
  $('seek').value=String(state.index);$('time-label').textContent=`${num(now,2)} s`;
  $('duration').textContent=`${num(now,2)} / ${num(duration,2)} s`;
  draw();
  if(state.index<windowSize()-1){state.request++;state.lastEnd=-1;state.response=null;waiting();return;}
  const end=windowSize()-1+Math.floor((state.index-windowSize()+1)/strideSize())*strideSize();
  if(end!==state.lastEnd){state.lastEnd=end;infer(end);}
}
async function infer(end) {
  if(!state.backend){$('prediction').textContent='后端不可用';return;}
  const token=++state.request,record=state.record,backend=state.backend;
  $('prediction').textContent='计算中…';$('score').textContent='—';$('nn-inline').textContent='计算中';
  $('prediction-detail').textContent=`窗口 ${end-windowSize()+1}–${end}`;
  $('nn-bar').style.width='0';$('class-scores').textContent='正在计算两类分数';
  $('baseline-inline').textContent='—';$('baseline-detail').textContent='等待当前窗口结果';
  $('inference-status').textContent=`请求窗口 ${end-windowSize()+1}–${end}`;
  const started=performance.now();
  try {
    const result=await post('/api/predict',{current_A:record.current_A.slice(end-windowSize()+1,end+1),sample_rate_hz:sampleRate(),backend,end_index:end});
    if(result.model_id!==state.manifest.model_id||result.backend!==backend||result.end_index!==end)throw new Error('服务返回的模型、后端或窗口与当前请求不一致。');
    result.roundtrip_ms=performance.now()-started;
    if(token===state.request)showPrediction(result);
  } catch(error) {
    if(token!==state.request)return;
    state.response=null;$('prediction').textContent='推理失败';$('prediction').className='mismatch';$('score').textContent='—';
    $('prediction-detail').textContent=error.message;$('nn-inline').textContent='未得到结果';$('nn-bar').style.width='0';
    $('class-scores').textContent='空载 — · 带载 —';$('baseline-inline').textContent='—';$('inference-status').textContent='失败不会判为空载';
    $('inference-provenance').textContent='请核对模型状态或服务日志，切换后端或重新开始可重试。';$('timing-note').textContent='未取得有效推理结果。';
  }
}
function showPrediction(result) {
  state.response=result;
  const mismatch=state.record.class_name&&result.class_name!==state.record.class_name;
  $('prediction').textContent=label(result.class_name);$('prediction').className=mismatch?'mismatch':'';
  $('prediction-detail').textContent=`窗口 ${result.end_index-windowSize()+1}–${result.end_index}${mismatch?' · 与真值不符':''}`;
  $('score').textContent=pct(result.scores?.loaded);$('nn-inline').textContent=label(result.class_name);
  $('nn-bar').style.width=`${Math.max(0,Math.min(100,(result.scores?.loaded||0)*100))}%`;
  $('class-scores').textContent=`空载 ${pct(result.scores?.no_load)} · 带载 ${pct(result.scores?.loaded)}`;
  $('baseline-inline').textContent=label(result.baseline?.class_name);
  $('baseline-detail').textContent=result.baseline?`窗口均值 ${num(result.baseline.mean_current_A)} A · 阈值 ${num(result.baseline.threshold_A)} A`:'当前结果未提供规则输出';
  const source=result.source==='same_model_cache'?'同模型 / 同输入的本页缓存':result.source==='live'?'实时计算':'已保存回放';
  $('inference-status').textContent=source;
  $('inference-provenance').textContent=`${result.model_id} · ${backendName(result.backend)} · ${result.execution_location || 'PC'} · ${source}`;
  $('timing-note').textContent=`PC 推理 ${num(result.pc_inference_ms)} ms · ${result.source==='same_model_cache'?'原请求':'本次请求'}往返 ${num(result.roundtrip_ms,1)} ms · 板端推理 / 事件响应时延：未测量`;
}
function draw() {
  const canvas=$('waveform'),record=state.record;if(!record||canvas.clientWidth===0)return;
  const width=canvas.clientWidth,height=310,dpr=window.devicePixelRatio||1;
  if(canvas.width!==Math.round(width*dpr)||canvas.height!==Math.round(height*dpr)){canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);}
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
  const left=52,right=52,top=26,bottom=34,w=width-left-right,h=height-top-bottom;
  const times=record.time_s,last=times[times.length-1]||1;
  const x=i=>left+times[i]/last*w;
  const extent=values=>{let lo=Infinity,hi=-Infinity;for(const v of values){lo=Math.min(lo,v);hi=Math.max(hi,v);}const pad=Math.max((hi-lo)*.13,.05);return [lo-pad,hi+pad];};
  const currentRange=extent(record.current_A),voltageRange=record.voltage_V?extent(record.voltage_V):null;
  const y=(value,range)=>top+h-(value-range[0])/(range[1]-range[0])*h;
  ctx.font='11px "Segoe UI",sans-serif';ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const yy=top+h*i/4;ctx.strokeStyle='#24344e';ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(width-right,yy);ctx.stroke();
    ctx.fillStyle='#86a6b9';ctx.textAlign='right';ctx.fillText((currentRange[1]-(currentRange[1]-currentRange[0])*i/4).toFixed(2),left-9,yy+4);
    if(voltageRange){ctx.fillStyle='#aa987d';ctx.textAlign='left';ctx.fillText((voltageRange[1]-(voltageRange[1]-voltageRange[0])*i/4).toFixed(1),width-right+9,yy+4);}
    ctx.fillStyle='#899bb8';ctx.textAlign='center';ctx.fillText((last*i/4).toFixed(2),left+w*i/4,height-12);
  }
  ctx.fillStyle='#62d5d0';ctx.textAlign='left';ctx.fillText('A',left,13);if(voltageRange){ctx.fillStyle='#e8b36b';ctx.textAlign='right';ctx.fillText('V',width-right,13);}
  ctx.fillStyle='#899bb8';ctx.textAlign='right';ctx.fillText('s',width-right+12,height-12);
  const end=state.index<windowSize()-1?state.index:windowSize()-1+Math.floor((state.index-windowSize()+1)/strideSize())*strideSize();
  const start=Math.max(0,end-windowSize()+1);
  ctx.fillStyle='#587bff18';ctx.fillRect(x(start),top,x(end)-x(start),h);
  ctx.strokeStyle='#6b91ff70';ctx.strokeRect(x(start),top,x(end)-x(start),h);
  function line(values,range,color){
    for(const future of [true,false]){
      ctx.save();ctx.beginPath();ctx.rect(left,top,future?w:Math.max(1,x(state.index)-left),h);ctx.clip();ctx.beginPath();
      // Keep long imported recordings responsive while retaining both extrema per pixel.
      const bin=Math.max(1,Math.floor(values.length/Math.max(1,w*2)));
      for(let i=0;i<values.length;i+=bin){let min=values[i],max=min;for(let j=i+1;j<Math.min(values.length,i+bin);j++){min=Math.min(min,values[j]);max=Math.max(max,values[j]);}if(i===0)ctx.moveTo(x(i),y(min,range));else ctx.lineTo(x(i),y(min,range));if(max!==min)ctx.lineTo(x(i),y(max,range));}
      ctx.strokeStyle=color;ctx.globalAlpha=future?.2:1;ctx.lineWidth=1.8;ctx.stroke();ctx.restore();
    }
  }
  if(voltageRange)line(record.voltage_V,voltageRange,'#e8b36b');line(record.current_A,currentRange,'#62d5d0');
  ctx.setLineDash([4,4]);ctx.strokeStyle='#ceddff99';ctx.beginPath();ctx.moveTo(x(state.index),top);ctx.lineTo(x(state.index),top+h);ctx.stroke();ctx.setLineDash([]);
  canvas.setAttribute('aria-label',`记录 ${record.run_id}，当前 ${times[state.index].toFixed(2)} 秒，电流 ${record.current_A[state.index].toFixed(3)} 安培，${state.index<windowSize()-1?'历史窗口尚未完整':`推理窗口 ${start} 至 ${end}`}`);
}

function renderReport() {
  const report=state.report,metrics=report.metrics||[];
  const quant=split=>metrics.find(m=>m.split===split&&m.backend==='ti_quant_pc');
  const a=quant('test'),b=quant('transfer_test');
  const cards=[['Motor A · 量化窗口准确率',pct(a?.window?.accuracy),`${a?.window?.n??'—'} 个完整窗口`],['Motor B · 量化窗口准确率',pct(b?.window?.accuracy),`${b?.window?.n??'—'} 个完整窗口`],['因果历史窗口',`${windowSize()} 点`,`${(windowSize()/sampleRate()).toFixed(2)} s 历史 · 每 ${strideSize()} 点更新`],['模型输入','单路电流','电压仅显示 · 类别不进入模型']];
  $('report-summary').innerHTML=cards.map(([title,value,note])=>`<div class="summary-card"><span>${title}</span><strong>${value}</strong><small>${note}</small></div>`).join('');
  $('report-results').innerHTML=['test','transfer_test'].map(split=>{
    const rows=metrics.filter(m=>m.split===split);
    const table=rows.map(m=>`<tr><td>${escapeHTML(backendName(m.backend))}</td><td>${pct(m.window?.accuracy)}</td><td>${pct(m.window?.balanced_accuracy)}</td><td>${pct(m.window?.recall?.loaded)}</td><td>${pct(m.window?.recall?.no_load)}</td><td>${pct(m.run?.accuracy)}</td></tr>`).join('');
    const matrices=rows.map(m=>{const matrix=m.window?.confusion_matrix,classes=report.class_names||['loaded','no_load'];if(!Array.isArray(matrix))return '';return `<div class="matrix-card"><h3>${escapeHTML(backendName(m.backend))}</h3><table class="confusion-table"><caption>窗口混淆矩阵 · 行是真值，列是预测</caption><thead><tr><th>真值 ↓ / 预测 →</th>${classes.map(c=>`<th>${label(c)}</th>`).join('')}</tr></thead><tbody>${matrix.map((row,i)=>`<tr><th>${label(classes[i])}</th>${row.map((value,j)=>`<td class="${i===j?'diagonal':'off-diagonal'}">${escapeHTML(value)}</td>`).join('')}</tr>`).join('')}</tbody></table><p>窗口 ${m.window.n??'—'} 个 · 完整实验 ${m.run?.n??'—'} 次</p></div>`;}).join('');
    return `<section class="evaluation-block"><h2>${splitName(split)}</h2><p>${split==='test'?'同一电机上的独立保留实验':'另一台电机；未参与训练、量化校准或模型选择'}</p><div class="table-wrap"><table><thead><tr><th>模型 / 规则</th><th>窗口准确率</th><th>平衡准确率</th><th>带载召回率</th><th>空载召回率</th><th>整次实验准确率</th></tr></thead><tbody>${table||'<tr><td colspan="6">尚无已验证的新模型评价结果。</td></tr>'}</tbody></table></div><div class="matrix-grid">${matrices}</div></section>`;
  }).join('');
  const threshold=report.baseline?.threshold_A;
  const limitations=report.limitations||[];
  $('report-method').innerHTML=`<p>模型版本：<code>${escapeHTML(report.model_id||state.manifest.model_id)}</code>。类别次序来自当前模型：${(report.class_names||['loaded','no_load']).map(label).join(' / ')}。</p><p>每次 140 点公开记录产生 2 个完整的 128 点窗口，结束序号 127 与 137。${Object.keys(state.manifest.fitted_parameters||{}).length?'预处理参数仅来自训练集。':'电流保留原始安培值，不做逐窗归一化。'}量化观察器只用训练集更新；验证集用于选择模型与规则阈值。${Number.isFinite(threshold)?`平均电流阈值为 ${num(threshold)} A。`:''}</p><p>整次实验指标由报告中的聚合规则计算，不代表每个窗口都正确。PC 请求耗时、NPU 推理耗时与实际事件响应时延是不同指标。</p>${limitations.map(value=>`<p>${escapeHTML(value)}</p>`).join('')}<details><summary>查看量化前后比较</summary><pre>${escapeHTML(JSON.stringify(report.quantization_comparison||{status:'not_measured'},null,2))}</pre></details>`;
  const errors=report.error_cases||[];
  $('report-errors').replaceChildren();
  if(!errors.length){$('report-errors').textContent='当前报告未记录量化模型的测试窗口误判。';}
  else {
    const note=document.createElement('p');note.textContent=`共 ${errors.length} 个误判窗口。点击记录，使用当前量化后端重新执行该窗口；全部记录见下载报告。`;$('report-errors').append(note);
    const list=document.createElement('div');list.className='error-case-list';
    for(const item of errors.slice(0,50)){
      const record=state.records.find(r=>r.run_id===item.run_id);
      const button=document.createElement('button');button.className='quiet-button error-case';button.disabled=!record;
      button.textContent=`${item.run_id} · ${item.start_index}–${item.end_index} · 真值 ${label((report.class_names||['loaded','no_load'])[item.class_index])} / 预测 ${label(item.ti_quant_pc?.class_name)}`;
      button.addEventListener('click',()=>{setTab('replay');$('split-filter').value=record.split;$('class-filter').value='all';if(state.backendInfo.backends.some(b=>b.id==='ti_quant_pc'&&b.available)){state.backend='ti_quant_pc';$('inference-backend').value=state.backend;updateBackendNote();}selectRecord(record);state.index=item.end_index;state.playPosition=item.end_index;updateFrame();});
      list.append(button);
    }
    $('report-errors').append(list);
  }
}
function renderDeployment() {
  const dep=state.deployment,m=state.manifest,stages=dep.stage_status||m.stage_status||{};
  $('deployment-model').textContent=m.architecture||m.model_name||'CLS_1k_NPU';
  $('deployment-contract').textContent=`${m.model_id} · ${m.task_id} · ${windowSize()} 点 / ${sampleRate()} Hz · 空载 / 带载`;
  const completed=['A1','A2','A3','A4','A5','A6','A7'].filter(id=>(typeof stages[id]==='object'?stages[id].status:stages[id])==='passed').length;
  $('deployment-overall').textContent=completed===7?'A 阶段 7 / 7 已通过':`A 阶段 ${completed} / 7 已通过`;
  $('deployment-overall').className=`delivery-badge ${completed===7?'ready':'pending'}`;
  $('deployment-cards').innerHTML=Object.entries(stageNames).map(([id,title])=>{const raw=stages[id],status=typeof raw==='object'?raw.status:(raw||'not_verified');let note=typeof raw==='object'?(raw.reason||raw.detail||''):'';if(id==='A3')note=dep.compilation?.reason||dep.compilation?.error||note;if(id.startsWith('B')&&!note&&status!=='passed')note='需要真实硬件或夹物实验依据';return `<article class="stage-card ${escapeHTML(status)}"><span class="stage-code">${id}</span><div><h3>${title}</h3><span class="stage-status">${escapeHTML(statusNames[status]||status)}</span>${note?`<p>${escapeHTML(note)}</p>`:''}</div></article>`;}).join('');
  $('deployment-backends').innerHTML=state.backendInfo.backends.map(b=>`<tr><td>${escapeHTML(b.label||backendName(b.id))}</td><td>${escapeHTML(b.execution_location||'未连接')}</td><td>${b.available?'可用':escapeHTML(b.reason||'不可用 / 待验证')}${b.runtime?` · ${escapeHTML(b.runtime)}`:''}</td></tr>`).join('');
  const details=[['模型 ID',m.model_id],['架构',m.architecture||m.model_name||'CLS_1k_NPU'],['数据 / 预处理版本',`${m.dataset_id||m.dataset_version||'见 manifest'} / ${m.preprocessing_version||'见 manifest'}`],['输入张量',`${JSON.stringify(m.input_shape)} · ${m.input_dtype||'float32'} · ${m.input_layout||'NCHW'}`],['信号与单位',JSON.stringify(m.signal_names||['current_A'])+' · '+JSON.stringify(m.signal_units||['A'])],['量化模式',`${m.quantization_mode||'见 manifest'} · 权重 ${m.weight_bits??'见 manifest'} bit · 激活 ${m.activation_bits??'见 manifest'} bit`],['输出解释',typeof m.output_decode==='string'?m.output_decode:JSON.stringify(m.output_decode||{})],['目标器件',dep.target_device||m.target_device||'F28P55']];
  $('manifest-details').innerHTML=details.map(([key,value])=>`<dt>${escapeHTML(key)}</dt><dd>${escapeHTML(value)}</dd>`).join('');
  $('deployment-json').textContent=JSON.stringify(dep,null,2);
}
async function refreshReport() {
  try {state.report=await fetchJSON('/api/report');renderReport();showGlobalError('');}
  catch(error){showGlobalError(`报告验证失败：${error.message}`);$('report-summary').replaceChildren();$('report-results').textContent='当前模型或报告未通过验证，不显示旧指标。';$('report-method').replaceChildren();$('report-errors').replaceChildren();}
}
async function refreshDeployment() {
  $('refresh-deployment').disabled=true;
  try { [state.deployment,state.backendInfo]=await Promise.all([fetchJSON('/api/deployment'),fetchJSON('/api/backends')]);renderDeployment();showGlobalError(''); }
  catch(error){showGlobalError(`部署状态读取失败：${error.message}`);$('deployment-overall').textContent='验证失败';$('deployment-cards').replaceChildren();}
  finally{$('refresh-deployment').disabled=false;}
}

function importStatus(message,type=''){ $('import-status').textContent=message;$('import-status').className=`import-status ${type}`; }
function setImportBusy(busy) {
  upload.busy=busy;
  $('run-import').disabled=busy||!upload.preview||previewColumns(upload.preview).length<2||!state.backend;
  $('run-import').textContent=busy?'正在处理…':'校验并生成回放';
  for(const id of ['import-file','import-sheet','reset-import','import-time-column','import-current-column','import-voltage-column','import-time-unit','import-current-unit','import-voltage-unit'])$(id).disabled=busy;
}
function openImport(open=true){$('import-panel').hidden=!open;$('open-import').setAttribute('aria-expanded',String(open));if(open){setTab('replay');stop();$('import-panel').scrollIntoView({behavior:'smooth',block:'start'});}}
function resetImport(){upload.request++;upload.filename='';upload.content_base64='';upload.preview=null;$('import-file').value='';$('import-configuration').hidden=true;$('import-file-info').textContent='首行为列标题；每个文件或工作表为一条连续记录，最大 10 MiB。';setImportBusy(false);importStatus('导入的记录只保留在当前页面中，刷新后清除。');}
function readBase64(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);reader.onerror=()=>reject(new Error('无法读取文件。'));reader.readAsDataURL(file);});}
function previewColumns(preview){return (preview.columns||[]).map((c,index)=>typeof c==='string'?{id:c,label:c}:{id:c.id??c.name??index,label:c.label??c.name??String(c.id)});}
function renderPreview(preview) {
  upload.preview=preview;const columns=previewColumns(preview);
  const sheets=(preview.sheets||[]).map(s=>typeof s==='string'?s:(s.name||s.id));
  $('import-sheet-row').hidden=sheets.length<2;
  $('import-sheet').innerHTML=sheets.map(s=>`<option value="${escapeHTML(s)}">${escapeHTML(s)}</option>`).join('');
  if(preview.sheet||preview.selected_sheet)$('import-sheet').value=preview.sheet||preview.selected_sheet;
  const expressions={time:/^(time|timestamp|时间|t)(\b|_|$)/i,current:/^(current|电流)(\b|_|$)/i,voltage:/^(voltage|motor.?voltage|电压)(\b|_|$)/i};
  for(const signal of ['time','current','voltage']){
    const select=$(`import-${signal}-column`);
    select.innerHTML=`<option value="">${signal==='voltage'?'不使用电压':'请选择'}</option>`+columns.map(c=>`<option value="${escapeHTML(c.id)}">${escapeHTML(c.label)}</option>`).join('');
    select.value=String(columns.find(c=>expressions[signal].test(c.label))?.id??'');suggestUnit(signal);
  }
  const rows=preview.rows||preview.preview_rows||[];
  $('import-preview-head').innerHTML=`<tr>${columns.map(c=>`<th>${escapeHTML(c.label)}</th>`).join('')}</tr>`;
  $('import-preview-body').innerHTML=rows.slice(0,8).map(row=>`<tr>${columns.map((c,i)=>`<td>${escapeHTML(Array.isArray(row)?row[i]:row[c.id]??row[c.label])}</td>`).join('')}</tr>`).join('');
  $('import-preview-count').textContent=`${preview.row_count??preview.rows_count??'—'} 行 · 显示前 ${Math.min(rows.length,8)} 行`;
  $('import-configuration').hidden=false;
}
function suggestUnit(signal){const value=$(`import-${signal}-column`).value,c=previewColumns(upload.preview||{}).find(c=>String(c.id)===value),name=(c?.label||'').replace(/_/g,' ');$(`import-${signal}-unit`).value=signal==='time'?(/\bms\b|毫秒/i.test(name)?'ms':/\bus\b|µs|μs|微秒/i.test(name)?'us':'s'):signal==='current'?(/\bmA\b|毫安/i.test(name)?'mA':'A'):(/\bmV\b|毫伏/i.test(name)?'mV':'V');}
async function previewUpload(sheet=null) {
  const token=++upload.request;setImportBusy(true);importStatus('正在读取列与内容预览…');
  try {const result=await post('/api/import/preview',{filename:upload.filename,content_base64:upload.content_base64,sheet});if(token!==upload.request)return;renderPreview(result);importStatus(result.preview_error||'请核对列映射、原始单位及连续采样时间。',result.preview_error?'error':'');}
  catch(error){if(token===upload.request){upload.preview=null;$('import-configuration').hidden=true;importStatus(error.message,'error');}}
  finally{if(token===upload.request)setImportBusy(false);}
}
async function chooseFile() {
  const file=$('import-file').files[0];if(!file)return resetImport();
  if(file.size>10*1024*1024){resetImport();importStatus('文件不能超过 10 MiB。','error');return;}
  upload.filename=file.name;upload.preview=null;$('import-configuration').hidden=true;setImportBusy(true);
  try{upload.content_base64=await readBase64(file);$('import-file-info').textContent=`${file.name} · ${(file.size/1024).toFixed(1)} KiB`;await previewUpload();}
  catch(error){importStatus(error.message,'error');setImportBusy(false);}
}
async function runImport() {
  if(upload.busy||!upload.preview)return;
  const time=$('import-time-column').value,current=$('import-current-column').value,voltage=$('import-voltage-column').value;
  if(!time||!current){importStatus('请选择时间列与电流列。','error');return;}
  const token=++upload.request,selectedBackend=state.backend;setImportBusy(true);importStatus('校验连续采样、单位与有效数值，并对每个完整因果窗口运行当前模型…');
  try {
    const result=await post('/api/import/run',{filename:upload.filename,content_base64:upload.content_base64,sheet:upload.preview.sheet||upload.preview.selected_sheet||null,time_column:time,current_column:current,voltage_column:voltage||null,time_unit:$('import-time-unit').value,current_unit:$('import-current-unit').value,voltage_unit:$('import-voltage-unit').value,backend:selectedBackend});
    if(token!==upload.request)return;
    const record=result.record;record.id=record.id||record.run_id;record.title=record.title||upload.filename;
    state.imported=state.imported.filter(r=>r.id!==record.id);state.imported.unshift(record);
    // Replay executes fresh requests; saved import outputs never mask artifact changes.
    $('split-filter').value='imported';$('class-filter').value='all';selectRecord(record);
    importStatus(`已导入 ${record.current_A.length} 点，完成 ${record.predictions.length} 个窗口的 ${backendName(selectedBackend)} 推理。没有真值标签，不计算准确率。${(result.warnings||[]).join(' ')}`,'success');
  } catch(error){if(token===upload.request)importStatus(error.message,'error');}
  finally{if(token===upload.request)setImportBusy(false);}
}

async function init() {
  try {
    const [data,report,backends,deployment]=await Promise.all([fetchJSON('/api/data'),fetchJSON('/api/report'),fetchJSON('/api/backends'),fetchJSON('/api/deployment')]);
    state.records=data.records;state.manifest=data.manifest;state.report=report;state.backendInfo=backends;state.deployment=deployment;
    if(!state.manifest||!Array.isArray(state.records))throw new Error('服务未提供有效的数据与模型契约。');
    $('header-model').textContent=state.manifest.model_id;
    $('window-caption').textContent=`${windowSize()} 点历史 · ${strideSize()} 点步长 · ${sampleRate()} Hz`;
    $('dataset-caption').textContent=`${state.records.length} 条测试记录 · ${windowSize()} 点因果窗口`;
    $('import-contract').textContent=`至少 ${windowSize()} 点连续数据；采样须匹配 ${sampleRate()} Hz，时间需严格递增。不自动补点、拼接或重采样；每 ${strideSize()} 点更新。短记录、NaN / Inf、异常间隔或不匹配单位将被拒绝。`;
    renderBackends();renderReport();renderDeployment();
    $('loading').hidden=true;$('app').hidden=false;
    if(state.records.length)selectRecord(state.records[0]);else renderList();
  } catch(error){$('loading').className='loading error';$('loading').textContent=`无法载入正式模型：${error.message} 请核对服务日志与 artifacts/active_model.json。`;}
}
for(const name of ['replay','report','deployment'])$(`${name}-tab`).addEventListener('click',()=>setTab(name));
$('split-filter').addEventListener('change',renderList);$('class-filter').addEventListener('change',renderList);
$('play').addEventListener('click',play);$('restart').addEventListener('click',()=>{if(state.record)selectRecord(state.record);});
$('seek').addEventListener('input',()=>{stop();state.index=Number($('seek').value);state.playPosition=state.index;updateFrame();});
$('inference-backend').addEventListener('change',()=>{state.backend=$('inference-backend').value;state.request++;state.lastEnd=-1;updateBackendNote();updateFrame();});
$('refresh-deployment').addEventListener('click',refreshDeployment);
$('open-import').addEventListener('click',()=>openImport());$('close-import').addEventListener('click',()=>openImport(false));
$('reset-import').addEventListener('click',resetImport);$('import-file').addEventListener('change',chooseFile);
$('import-sheet').addEventListener('change',()=>previewUpload($('import-sheet').value));$('run-import').addEventListener('click',runImport);
for(const signal of ['time','current','voltage'])$(`import-${signal}-column`).addEventListener('change',()=>suggestUnit(signal));
window.addEventListener('resize',()=>requestAnimationFrame(draw));
init();
