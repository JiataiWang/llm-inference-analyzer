"""Exercise the canvas event handlers without network, torch or a browser."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import forward_report
import forward_source
from test_forward_graph import DENSE, MOE


HERE = Path(__file__).resolve().parent
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
JS = shutil.which("node") or shutil.which("jsc") or shutil.which(JSC)


class ForwardCanvasTest(unittest.TestCase):
    @unittest.skipUnless(JS, "requires Node.js or JavaScriptCore")
    def test_interactions(self):
        with patch.object(forward_source, "_load", side_effect=FileNotFoundError):
            reports = [forward_report.build(cfg) for cfg in (DENSE, MOE)]
        sample = '''
class Dense:
    def forward(self, x):
        return x
class Sparse:
    def forward(self, x):
        return x + 1
class SampleModel:
    def __init__(self, flag):
        self.mlp = Dense() if flag else Sparse()
    def forward(self, x):
        y = self.mlp(x)
        return y
'''
        with patch.object(forward_source, "_load", return_value=(sample, "local", "")):
            reports.append(forward_report.build({"model_type": "sample"}))
        script = "const reports=" + json.dumps(reports) + ";\n"
        script += (HERE / "forward_canvas.js").read_text(encoding="utf-8")
        script += r"""
const ui={};
function get(key){
  return ui[key]??={
    style:{},dataset:{},classList:{toggle(){},add(){},remove(){}},
    querySelector:get,querySelectorAll:()=>[],setAttribute(){},focus(){},
    addEventListener(event,cb){this[event]=cb;},setPointerCapture(){},
    clientWidth:954,clientHeight:608,scrollTop:0
  };
}
const document={getElementById:get,addEventListener(){},body:{classList:{contains(){return true;}}}};
const AbortController=class{abort(){}};
const fc=get('.fc'),nodes=get('.fc-nodes'),dock=get('.fc-dock'),plane=get('.fc-plane');
function check(ok,label){if(!ok)throw Error(label);}
function openGraph(i){ForwardCanvas.sync({model:'Example',lang:'zh',forward:reports[i]});}
function act(act){fc.click({target:{closest(){return {dataset:{act}};}}});}
function tap(key,id,timeStamp){
  const target={closest(name){return name==='[data-'+key+']'?{dataset:{[key]:id}}:null;}};
  for(const type of ['pointerdown','pointerup']){
    plane[type]({type,target,timeStamp,pointerId:1,button:0,clientX:1,clientY:1});
  }
}
openGraph(0);
check(nodes.innerHTML.includes('1 × 128 × 5120'),'initial shape');
tap('wire','1',5);
check(dock.innerHTML.includes('已选连线'),'edge');
tap('node','layers',500);
tap('node','layers',700);
act('child:attn');
check(nodes.innerHTML.includes('1 × 128 × 8192'),'expanded projection');
act('decode');
fc.change({target:{dataset:{field:'P'},value:4095,min:0,max:16777216}});
check(nodes.innerHTML.includes('1 × 8 × 4096 × 128'),'decode cache');
act('child:core');
check(nodes.innerHTML.includes('1 × 64 × 1 × 4096'),'decode scores');
act('sym');
check(nodes.innerHTML.includes('B × 64 × S × P+S'),'symbolic');
act('find');
get('input').oninput({target:{value:'k_proj'}});
act('match:0');
check(dock.innerHTML.includes('k_proj'),'search');
openGraph(1);
act('child:layers');
act('child:ffn');
check(nodes.innerHTML.includes('topk'),'expert routing');
openGraph(2);
act('child:s0');
check(get('.fc-palette').innerHTML.includes('choice:ast_Sparse'),'source choices');
act('choice:ast_Dense');
check(get('.fc-crumbs').innerHTML.includes('Dense'),'selected implementation');
check(!/NaN|Infinity|undefined/.test(get('.fc-edges').innerHTML),'edge geometry');
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.js"
            path.write_text(script, encoding="utf-8")
            subprocess.run([JS, str(path)], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
