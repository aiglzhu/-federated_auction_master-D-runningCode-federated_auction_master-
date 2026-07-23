"""Append-only training metrics and a dependency-free local dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


_DASHBOARD = """<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><title>FLTA Training Dashboard</title>
<style>body{font:15px system-ui;margin:24px;color:#152238}h1{margin-bottom:4px}.cards{display:flex;gap:12px;flex-wrap:wrap}.card{padding:12px 16px;background:#f3f6fa;border-radius:8px;min-width:150px}.value{font-size:24px;font-weight:650}canvas{border:1px solid #d8e0ea;border-radius:8px;width:100%;max-width:950px;height:250px;margin:16px 0}</style></head>
<body><h1>FLTA DDQN Training</h1><p>Auto-refreshes every 2 seconds.</p><div class=\"cards\" id=\"cards\"></div>
<h3>Mean TD loss</h3><canvas id=\"loss\" width=\"950\" height=\"250\"></canvas>
<h3>Total utility and completion rate</h3><canvas id=\"utility\" width=\"950\" height=\"250\"></canvas>
<script>
const file='metrics.jsonl';
function graph(id, series){const c=document.getElementById(id),x=c.getContext('2d'),w=c.width,h=c.height;x.clearRect(0,0,w,h);x.fillStyle='#fff';x.fillRect(0,0,w,h);let vals=series.flatMap(s=>s.values).filter(Number.isFinite);if(!vals.length)return;let lo=Math.min(...vals),hi=Math.max(...vals);if(lo===hi){lo-=1;hi+=1}x.strokeStyle='#d8e0ea';for(let i=0;i<5;i++){let y=20+i*(h-40)/4;x.beginPath();x.moveTo(35,y);x.lineTo(w-10,y);x.stroke()}series.forEach(s=>{x.strokeStyle=s.color;x.lineWidth=2;x.beginPath();s.values.forEach((v,i)=>{let px=35+(w-45)*(i/Math.max(1,s.values.length-1));let py=20+(h-40)*(1-(v-lo)/(hi-lo));i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()});x.fillStyle='#445';x.fillText(lo.toFixed(3),2,h-15);x.fillText(hi.toFixed(3),2,25);}
async function refresh(){try{let t=await (await fetch(file+'?t='+Date.now())).text();let rows=t.trim().split('\\n').filter(Boolean).map(JSON.parse);if(!rows.length)return;let a=rows.at(-1);document.getElementById('cards').innerHTML=`<div class=\"card\">Batch<div class=\"value\">${a.batch_index}</div></div><div class=\"card\">Total utility<div class=\"value\">${a.total_utility.toFixed(3)}</div></div><div class=\"card\">Completion rate<div class=\"value\">${(100*a.completion_rate).toFixed(1)}%</div></div><div class=\"card\">Mean batch time<div class=\"value\">${(1000*a.mean_batch_time_s).toFixed(2)} ms</div></div>`;graph('loss',[{values:rows.map(r=>r.mean_td_loss),color:'#e06c75'}]);graph('utility',[{values:rows.map(r=>r.total_utility),color:'#247ba0'},{values:rows.map(r=>r.completion_rate),color:'#70c1b3'}]);}catch(e){console.log(e)}}refresh();setInterval(refresh,2000);
</script></body></html>"""


class TrainingMonitor:
    def __init__(self, log_path: str) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")
        self.dashboard_path = self.log_path.parent / "dashboard.html"
        self.dashboard_path.write_text(_DASHBOARD, encoding="utf-8")

    def log(self, event: Dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
