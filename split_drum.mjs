import {readdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join,relative} from 'node:path';
import {createHash} from 'node:crypto';
const [root,out]=process.argv.slice(2);
const labels=['良品','轻微','中等','严重'];
const rows=[], hashes=new Map();
const notes=new Map(), formats=new Set();
let unequal=0;
for (const [labelId,label] of labels.entries()){
  const dir=join(root,label+'0423-0529');
  for(const name of readdirSync(dir).sort()){
    if(!name.toLowerCase().endsWith('.wav')) continue;
    const parts=name.match(/^(?:(\d{4})-+)?([A-D]?)(\d+)([^-]*)-(\d+)-\d{1,2}：\d{2}：\d{2}-/u);
    if(!parts) throw Error('Unparsed name '+name);
    const [,date,prefix,num,note,repeat]=parts;
    const group=(prefix||'A')+Number(num);
    if(note) notes.set(group,note);
    const path=join(dir,name);
    const wav=readFileSync(path);
    if(wav.toString('ascii',0,4)!=='RIFF'||wav.toString('ascii',8,12)!=='WAVE') throw Error(path);
    let fmt,data;
    for(let i=12;i+8<=wav.length;){
      const size=wav.readUInt32LE(i+4), offset=i+8, type=wav.toString('ascii',i,i+4);
      if(offset+size>wav.length) throw Error('Truncated '+path);
      if(type==='fmt ') fmt=wav.subarray(offset,offset+size);
      if(type==='data') data=wav.subarray(offset,offset+size);
      i=offset+size+(size%2);
    }
    const format=[fmt.readUInt16LE(0),fmt.readUInt16LE(2),fmt.readUInt32LE(4),fmt.readUInt16LE(14),data.length/6];
    formats.add(format.join('/'));
    if(![1,65534].includes(format[0])||format[1]!==2||format[2]!==48000||format[3]!==24||data.length%6!==0||data.length<415200*6||
       (format[0]===65534&&fmt.readUInt32LE(24)!==1)) throw Error('Unexpected format '+format);
    const drum=Buffer.allocUnsafe(280800*3);
    let channelsDiffer=false;
    for(let i=134400*6,j=0;j<drum.length;i+=6,j+=3){
      drum[j]=data[i]; drum[j+1]=data[i+1]; drum[j+2]=data[i+2];
      channelsDiffer ||= data[i]!==data[i+3]||data[i+1]!==data[i+4]||data[i+2]!==data[i+5];
    }
    unequal+=Number(channelsDiffer);
    const hash=createHash('sha256').update(drum).digest('hex');
    const row={path:relative(root,path).replaceAll('\\','/'), label, labelId, group, date:date||'', repeat, hash};
    rows.push(row);
    if(!hashes.has(hash)) hashes.set(hash,[]);
    hashes.get(hash).push(row);
  }
}
const groups=Map.groupBy(rows,r=>r.group);
for(const files of groups.values()) if(new Set(files.map(r=>r.label)).size!==1) throw Error('Group crosses labels');
const exactDuplicates=[...hashes.values()].filter(files=>files.length>1);
if(exactDuplicates.some(files=>new Set(files.map(f=>f.group)).size>1)){
  console.log(exactDuplicates.map(files=>files.map(f=>f.path)));
  throw Error('Exact duplicate spans groups');
}
const counts={};
let rng=42;
function random(){
  rng=(Math.imul(1664525,rng)+1013904223)>>>0;
  return rng/4294967296;
}
const names=['train','val','test'];
for(const label of labels){
  const ids=[...groups.keys()].filter(g=>groups.get(g)[0].label===label).sort();
  const total=ids.reduce((sum,id)=>sum+groups.get(id).length,0);
  const targets=[total*.70,total*.15,total*.15];
  let bestScore=Infinity,bestAssignment;
  for(let attempt=0;attempt<512;attempt++){
    const shuffled=[...ids];
    for(let i=shuffled.length-1;i>0;i--){
      const j=Math.floor(random()*(i+1));
      [shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];
    }
    const samples=[0,0,0], assigned=[[],[],[]];
    for(const id of shuffled){
      const n=groups.get(id).length;
      const costs=targets.map((target,k)=>((samples[k]+n-target)**2-(samples[k]-target)**2)/target);
      const k=costs.indexOf(Math.min(...costs));
      samples[k]+=n;
      assigned[k].push(id);
    }
    const score=samples.reduce((sum,n,k)=>sum+(n-targets[k])**2,0);
    if(score<bestScore){bestScore=score;bestAssignment=assigned;}
  }
  counts[label]=bestAssignment.map((ids,k)=>{
    let n=0;
    for(const id of ids) for(const row of groups.get(id)){row.split=names[k];n++;}
    return {samples:n,groups:ids.length};
  });
}
for(const files of [...groups.values(),...hashes.values()]){
  if(new Set(files.map(r=>r.split)).size!==1)throw Error('Split leakage');
}
const quote=value=>'"'+String(value).replaceAll('"','""')+'"';
const fields=['split','label','labelId','group','date','repeat','path','hash'];
const text=[fields.join(','),...rows.map(row=>fields.map(key=>quote(row[key])).join(','))].join('\r\n');
writeFileSync(out,'\uFEFF'+text+'\r\n',{flag:'wx'});
console.log(JSON.stringify({total:rows.length,groups:groups.size,formats:[...formats],unequalDrumChannels:unequal,exactDuplicateSets:exactDuplicates.length,notes:[...notes],counts}));

