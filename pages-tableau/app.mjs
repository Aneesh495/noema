const $=id=>document.getElementById(id);let worker=null,next=0,current=0,ready=false;
const cell=(tag,text)=>{const el=document.createElement(tag);el.textContent=text;return el};
function clear(){for(const id of ["verdict","branchCount","rowCount","normalized"])$(id).textContent="—";$("counter").textContent="";$("receipt").textContent="";for(const id of ["branches","thead","tbody"])$(id).replaceChildren()}
function render(r){
 clear();
 if(r.error){$("status").textContent=r.error;return}
 $("receipt").textContent=JSON.stringify(r,null,2);$("verdict").textContent=r.valid?"Tautology":"Counterexample";$("branchCount").textContent=String(r.branches.length);$("rowCount").textContent=String(r.truthTable.length);$("normalized").textContent=r.formula;
 $("counter").textContent=r.counterexample?"Independent counterexample: "+Object.entries(r.counterexample).map(([k,v])=>k+" = "+(v?"true":"false")).join(", "):"All native refutation branches close; independent truth table is all true.";
 $("branches").replaceChildren(...r.branches.map((b,i)=>{let d=document.createElement("article");d.className="branch";d.dataset.closed=String(b.closed);d.append(cell("h3","Branch "+(i+1)+" · "+(b.closed?"Closed":"Open")));let list=document.createElement("ul");list.append(...b.formulas.map(t=>cell("li",t)));d.append(list,cell("p",b.contradictions.length?"Contradiction: "+b.contradictions.join(", "):"No atomic contradiction"));return d}));
 let h=document.createElement("tr");h.append(...[...r.atoms,"Formula"].map(t=>cell("th",t)));$("thead").replaceChildren(h);
 $("tbody").replaceChildren(...r.truthTable.map(row=>{let tr=document.createElement("tr");for(const a of r.atoms)tr.append(cell("td",row.values[a]?"T":"F"));let td=cell("td",row.truth?"T":"F");td.dataset.false=String(!row.truth);tr.append(td);return tr}));
 $("status").textContent="Original native tableau and independent truth table agree.";
}
function run(input){if(!ready)return;current=++next;$("run").disabled=true;clear();$("status").textContent="Running the local tableau…";worker.postMessage({id:current,input})}
if(typeof document!=="undefined"){
 worker=new Worker("./worker.js");worker.onmessage=({data})=>{if(data.ready){ready=true;$("runtime").textContent="Local Python ready";$("run").disabled=false;run($("formula").value);return}if(data.fatal){$("status").textContent="Native runtime unavailable.";return}if(data.id!==current)return;$("run").disabled=false;if(data.error){clear();$("status").textContent="Native verification failed: "+data.error;return}render(data.result)};
 $("form").addEventListener("submit",e=>{e.preventDefault();run($("formula").value)});
 fetch("./fixtures.json").then(r=>r.json()).then(d=>{for(const c of d.cases){let b=cell("button",c.name);b.type="button";b.onclick=()=>{$("formula").value=c.input;run(c.input)};$("fixtures").append(b)}$("source").append(document.createTextNode(" · captured source "+d.source))}).catch(()=>{});
}
