const fs=require('fs');
const html=fs.readFileSync(process.argv[2],'utf8');
const src=html.match(/<script id="twin-model">([\s\S]*?)<\/script>/)[1];
const m={exports:{}}; new Function('module',src)(m); const T=m.exports;
const ref=JSON.parse(fs.readFileSync(process.argv[3],'utf8')).day28;
const map={faster:'differentiate',slower:'retain'}, rd={white:'vasc_neut',stem:'S',red:'ery'};
let worst=0;
for(const d of [1,2,4]) for(const mech of ['faster','slower']) for(const r of ['white','stem','red']){
  const f=T.forecast(mech,T.CREW_MEAN_STEM,d,r); const js=f[f.length-1], py=ref[`${map[mech]} ${d}Gy`][rd[r]];
  const rel=Math.abs(js-py)/Math.abs(py); worst=Math.max(worst,rel);
  console.log(`${d}Gy ${mech.padEnd(6)} ${r.padEnd(5)} js ${js.toFixed(5)} py ${py.toFixed(5)} diff ${(100*rel).toFixed(3)}%`);
}
console.log('worst relative difference',(100*worst).toFixed(3)+'%');
