importScripts("./pyodide/pyodide.js");
const ready=(async()=>{
 const py=await loadPyodide({indexURL:new URL("./pyodide/",self.location.href).href});
 py.FS.mkdirTree("/noema-tableau");
 for(const name of ["tableau.py","adapter.py"]){const r=await fetch("./"+name);if(!r.ok)throw Error("Native source unavailable");py.FS.writeFile("/noema-tableau/"+name,new Uint8Array(await r.arrayBuffer()))}
 py.runPython("import sys; sys.path.insert(0, '/noema-tableau'); from adapter import dispatch");
 return py.globals.get("dispatch");
})();
ready.then(()=>self.postMessage({ready:true})).catch(e=>self.postMessage({fatal:String(e.message||e)}));
let queue=Promise.resolve();
self.onmessage=({data})=>{queue=queue.then(async()=>{try{if(typeof data.input!=="string"||data.input.length>120)throw Error("Input limit exceeded");const call=await ready;self.postMessage({id:data.id,result:JSON.parse(call(data.input))})}catch(e){self.postMessage({id:data.id,error:String(e.message||e)})}})};
