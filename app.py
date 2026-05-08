# ==================== 模块导入 ====================
from flask import Flask, render_template_string, request, jsonify
from PIL import Image as PILImage
import cv2
import numpy as np
import io
import base64
import os
import threading
from datetime import datetime
import webbrowser

# ==================== 初始化 ====================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# 路径
PROGRAM_DIR = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(PROGRAM_DIR):
    PROGRAM_DIR = os.getcwd()

# 线程锁
_state_lock = threading.Lock()
_image_store_lock = threading.Lock()

# 图片存储
image_store = {}
image_id_counter = 0
MAX_IMAGES_IN_MEMORY = 50

# 全局状态
class ThreadSafeState:
    def __init__(self):
        self._state = {
            'uploaded_images': [],
            'split_image_list': [],
            'direct_images': [],
            'region_images': [None] * 8
        }
    def get(self, key):
        with _state_lock:
            return self._state.get(key)
    def set(self, key, value):
        with _state_lock:
            self._state[key] = value
    def get_dict(self):
        with _state_lock:
            return self._state.copy()

global_state = ThreadSafeState()

# ==================== 工具函数 ====================
def pil_to_base64(img: PILImage.Image, format: str = 'JPEG') -> str:
    if img.mode == 'RGBA' and format == 'JPEG':
        img = img.convert('RGB')
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/{format.lower()};base64,{img_base64}"

def get_next_image_id():
    global image_id_counter
    with _image_store_lock:
        image_id_counter += 1
        if len(image_store) > MAX_IMAGES_IN_MEMORY:
            keys = list(image_store.keys())[:10]
            for k in keys:
                del image_store[k]
        return f"img_{image_id_counter}"

# ==================== 图片拆分检测（已修复） ====================
def has_white_border(img_cv):
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape  # 修复：变量名避免后续覆盖
    _, binary = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)
    
    col_white = binary.sum(axis=0) / (255 * h_img)
    v_lines = np.where(col_white > 0.95)[0]
    
    row_white = binary.sum(axis=1) / (255 * w_img)
    h_lines = np.where(row_white > 0.95)[0]
    
    def merge(lines):
        if lines.size == 0:  # 修复：numpy数组空判断
            return []
        lines = sorted(lines)
        res = []
        cur = [lines[0]]
        for x in lines[1:]:
            if x == cur[-1] + 1:
                cur.append(x)
            else:
                res.append(int(np.mean(cur)))
                cur = [x]
        res.append(int(np.mean(cur)))
        return res
    
    v_merged = merge(v_lines)
    h_merged = merge(h_lines)
    
    margin = 20
    # 修复：使用正确的图片尺寸进行边界过滤
    v_filtered = [x for x in v_merged if margin < x < w_img - margin]
    h_filtered = [y for y in h_merged if margin < y < h_img - margin]
    
    return len(v_filtered) + len(h_filtered) > 0, (v_filtered, h_filtered)

# ==================== 页面 ====================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>图片拼合工具</title>
    <style>
        *{box-sizing:border-box;margin:0;padding:0;font-family:Arial}
        body{background:#f5f7fa;padding:20px;}
        .container{max-width:1000px;margin:0 auto;}
        .header{background:#2563eb;color:white;padding:20px;border-radius:12px;text-align:center;margin-bottom:20px;}
        .card{background:white;padding:20px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,0.08);margin-bottom:20px;}
        button{background:#2563eb;color:white;border:none;padding:12px 24px;border-radius:8px;cursor:pointer;}
        button.secondary{background:#666;}
        .img-row{display:flex;gap:12px;overflow-x:auto;padding:10px 0;}
        .img-card{flex:0 0 120px;height:100px;border:2px dashed #ccc;border-radius:8px;display:flex;align-items:center;justify-content:center;cursor:pointer;position:relative;}
        .img-card.selected{border-color:#2563eb;background:#eff6ff;}
        .img-card img{width:100%;height:100%;object-fit:cover;}
        .img-card .delete{position:absolute;top:4px;right:4px;background:red;color:white;width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:14px;}
        .grid-2{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:8px;}
        .grid-3{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}
        .region{aspect-ratio:16/9;border:2px dashed #ccc;border-radius:8px;display:flex;align-items:center;justify-content:center;cursor:pointer;}
        .region img{width:100%;height:100%;object-fit:fill;}
        .preview-img{max-width:100%;border-radius:8px;}
    </style>
</head>
<body>
    <div class="container">
        <div class="header"><h1>图片拼合工具</h1></div>
        <div class="card">
            <label>待拆分原图</label>
            <input type="file" id="upload_original" accept="image/*" multiple><br>
            <div id="uploaded_row" class="img-row"></div>
        </div>
        <div class="card">
            <label>直达可用图片</label>
            <input type="file" id="upload_direct" accept="image/*" multiple><br>
            <div id="direct_row" class="img-row"></div>
        </div>
        <button onclick="splitImages()">拆分原图</button>
        <div class="card">
            <label>拆分后图片（点击选中）</label>
            <div id="split_row" class="img-row"></div>
        </div>
        <div class="card">
            <label>拼合区（点击放置）</label>
            <div class="grid-2">
                <div class="region" data-region="0" onclick="placeImage(0)">区域1</div>
                <div class="region" data-region="1" onclick="placeImage(1)">区域2</div>
            </div>
            <div class="grid-3">
                <div class="region" data-region="2" onclick="placeImage(2)">区域3</div>
                <div class="region" data-region="3" onclick="placeImage(3)">区域4</div>
                <div class="region" data-region="4" onclick="placeImage(4)">区域5</div>
            </div>
            <div class="grid-3">
                <div class="region" data-region="5" onclick="placeImage(5)">区域6</div>
                <div class="region" data-region="6" onclick="placeImage(6)">区域7</div>
                <div class="region" data-region="7" onclick="placeImage(7)">区域8</div>
            </div>
        </div>
        <button onclick="generatePreview()">生成预览</button>
        <button class="secondary" onclick="saveImage()">另存为</button>
        <div class="card">
            <img id="preview_image" class="preview-img" style="display:none;">
        </div>
    </div>
    <script>
        let selectedSplitIdx = null;
        let selectedDirectIdx = null;
        let uploadedImages = [];
        let directImages = [];
        let splitImagesList = [];
        let regionImages = [null,null,null,null,null,null,null,null];
        // 上传原图
        document.getElementById('upload_original').addEventListener('change', async e=>{
            for(let f of e.target.files){
                let fd = new FormData(); fd.append('file',f);
                let r = await fetch('/upload_original', {method:'POST', body:fd});
                let j = await r.json();
                if(j.success){
                    uploadedImages.push({id:j.id, src:j.src});
                    refreshUploaded();
                }
            }
        });
        // 上传直达图
        document.getElementById('upload_direct').addEventListener('change', async e=>{
            for(let f of e.target.files){
                let fd = new FormData(); fd.append('file',f);
                let r = await fetch('/upload_direct', {method:'POST', body:fd});
                let j = await r.json();
                if(j.success){
                    directImages.push({id:j.id, src:j.src});
                    refreshDirect();
                }
            }
        });
        function refreshUploaded(){
            let c = document.getElementById('uploaded_row');
            c.innerHTML = '';
            uploadedImages.forEach((img,i)=>{
                let d = document.createElement('div');
                d.className='img-card';
                d.innerHTML=`<img src="${img.src}"><div class="delete" onclick="delUploaded(${i})">×</div>`;
                c.appendChild(d);
            });
        }
        function refreshDirect(){
            let c = document.getElementById('direct_row'); c.innerHTML='';
            directImages.forEach((img,i)=>{
                let d=document.createElement('div');
                d.className='img-card'+(selectedDirectIdx===i?' selected':'');
                d.innerHTML=`<img src="${img.src}"><div class="delete" onclick="delDirect(${i})">×</div>`;
                d.onclick=()=>{selectedDirectIdx=i; selectedSplitIdx=null; refreshDirect(); refreshSplit();};
                c.appendChild(d);
            });
        }
        function refreshSplit(){
            let c=document.getElementById('split_row'); c.innerHTML='';
            splitImagesList.forEach((img,i)=>{
                let d=document.createElement('div');
                d.className='img-card'+(selectedSplitIdx===i?' selected':'');
                d.innerHTML=`<img src="${img.src}">`;
                d.onclick=()=>{selectedSplitIdx=i; selectedDirectIdx=null; refreshSplit(); refreshDirect();};
                c.appendChild(d);
            });
        }
        window.delUploaded=async(i)=>{
            await fetch('/delete_uploaded/'+uploadedImages[i].id, {method:'POST'});
            uploadedImages.splice(i,1); refreshUploaded();
        }
        window.delDirect=async(i)=>{
            await fetch('/delete_direct/'+directImages[i].id, {method:'POST'});
            directImages.splice(i,1); selectedDirectIdx=null; refreshDirect();
        }
        window.splitImages=async()=>{
            let r=await fetch('/split_images',{method:'POST'});
            let j=await r.json();
            if(j.success){splitImagesList=j.images; selectedSplitIdx=null; refreshSplit();}
            else alert(j.error);
        }
        window.placeImage=async(reg)=>{
            let id=null;
            if(selectedDirectIdx!==null) id=directImages[selectedDirectIdx].id;
            else if(selectedSplitIdx!==null) id=splitImagesList[selectedSplitIdx].id;
            else{alert("请先选图");return;}
            let r=await fetch('/place_image',{method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({region_idx:reg, img_id:id})});
            let j=await r.json();
            if(j.success){
                regionImages[reg]=j.src;
                document.querySelectorAll('.region')[reg].innerHTML=`<img src="${j.src}">`;
            }
        }
        window.generatePreview=async()=>{
            let r=await fetch('/generate_preview',{method:'POST'});
            let j=await r.json();
            if(j.success){
                document.getElementById('preview_image').src=j.src;
                document.getElementById('preview_image').style.display='block';
            }else alert(j.error);
        }
        window.saveImage=async()=>{
            let r=await fetch('/save_image',{method:'POST'});
            let j=await r.json();
            if(!j.success){alert(j.error);return;}
            
            let isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
            if(isIOS){
                let m=document.createElement('div');
                m.style.cssText='position:fixed;inset:0;background:rgba(0,0,0,.9);z-index:9999;display:flex;flex-direction:column;align-items:center;justify:center;';
                let t=document.createElement('div'); t.innerText='长按图片 → 添加到照片'; t.style.color='white'; t.style.marginBottom='20px';
                let i=document.createElement('img'); i.src=j.src; i.style.maxWidth='90%'; i.style.maxHeight='80%';
                let b=document.createElement('button'); b.innerText='关闭'; b.onclick=()=>document.body.removeChild(m);
                m.append(t,i,b); document.body.append(m);
                alert('已生成，请长按保存备份：'+j.path);
            }else{
                let a=document.createElement('a');
                a.href=j.src; a.download='拼合结果.jpg';
                document.body.appendChild(a); a.click(); a.remove();
                alert('已保存：'+j.path);
            }
        }
    </script>
</body>
</html>
"""

# ==================== API ====================
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload_original', methods=['POST'])
def upload_original():
    f = request.files['file']
    img = PILImage.open(f.stream)
    img_id = get_next_image_id()
    with _image_store_lock:
        image_store[img_id] = img
    global_state.get('uploaded_images').append(img_id)
    return jsonify(success=True, id=img_id, src=pil_to_base64(img))

@app.route('/upload_direct', methods=['POST'])
def upload_direct():
    f = request.files['file']
    img = PILImage.open(f.stream)
    img_id = get_next_image_id()
    with _image_store_lock:
        image_store[img_id] = img
    global_state.get('direct_images').append(img_id)
    return jsonify(success=True, id=img_id, src=pil_to_base64(img))

@app.route('/delete_uploaded/<img_id>', methods=['POST'])
def del_uploaded(img_id):
    if img_id in global_state.get('uploaded_images'):
        global_state.get('uploaded_images').remove(img_id)
        with _image_store_lock:
            if img_id in image_store: del image_store[img_id]
    return jsonify(success=True)

@app.route('/delete_direct/<img_id>', methods=['POST'])
def del_direct(img_id):
    if img_id in global_state.get('direct_images'):
        global_state.get('direct_images').remove(img_id)
        with _image_store_lock:
            if img_id in image_store: del image_store[img_id]
    return jsonify(success=True)

@app.route('/split_images', methods=['POST'])
def split_images():
    ups = global_state.get('uploaded_images')
    if not ups: return jsonify(success=False, error="请上传原图")
    out = []
    for img_id in ups:
        pil_img = image_store[img_id]
        img_np = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        h_img, w_img = img_np.shape[:2]
        has_split, (v_lines, h_lines) = has_white_border(img_np)
        if has_split:
            xs = [0]+v_lines+[w_img]
            ys = [0]+h_lines+[h_img]
            for yi in range(len(ys)-1):
                y1,y2 = ys[yi], ys[yi+1]
                for xi in range(len(xs)-1):
                    x1,x2 = xs[xi], xs[xi+1]
                    if x2-x1<50 or y2-y1<50: continue
                    crop = img_np[y1:y2, x1:x2]
                    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
                    _, bin = cv2.threshold(gray,245,255,cv2.THRESH_BINARY_INV)
                    cnts,_ = cv2.findContours(bin,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        x,y,w,h = cv2.boundingRect(max(cnts,key=cv2.contourArea))
                        crop = crop[y:y+h, x:x+w]
                    p = PILImage.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                    mid = get_next_image_id()
                    with _image_store_lock:
                        image_store[mid] = p
                    out.append({'id':mid, 'src':pil_to_base64(p)})
        else:
            h,w = img_np.shape[:2]
            hh,wh = h//2, w//2
            for (x1,y1,x2,y2) in [(0,0,wh,hh),(wh,0,w,hh),(0,hh,wh,h),(wh,hh,w,h)]:
                crop = img_np[y1:y2, x1:x2]
                p = PILImage.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                mid = get_next_image_id()
                with _image_store_lock:
                    image_store[mid] = p
                out.append({'id':mid, 'src':pil_to_base64(p)})
    global_state.set('split_image_list', [x['id'] for x in out])
    return jsonify(success=True, images=out)

@app.route('/place_image', methods=['POST'])
def place_image():
    d = request.json
    reg = d['region_idx']
    img_id = d['img_id']
    img = image_store[img_id]
    global_state.get('region_images')[reg] = img_id
    return jsonify(success=True, src=pil_to_base64(img))

def create_final_image():
    regions = []
    for i in global_state.get('region_images'):
        if i and i in image_store: regions.append(image_store[i])
        else: regions.append(None)
    if not any(regions): return None
    gap = 40
    small_w = 1360
    big_w = 2040
    total_w = small_w*3 + gap*2
    total_h = 1147 + gap + 956 + gap + 957
    canvas = PILImage.new('RGB', (total_w, total_h), 'white')
    layout = [
        (0,0,big_w,1147), (total_w-big_w,0,big_w,1147),
        (0,1147+gap,small_w,956), (small_w+gap,1147+gap,small_w,956), (small_w*2+gap*2,1147+gap,small_w,956),
        (0,1147+gap+956+gap,small_w,957), (small_w+gap,1147+gap+956+gap,small_w,957), (small_w*2+gap*2,1147+gap+956+gap,small_w,957)
    ]
    for i,(x,y,tw,th) in enumerate(layout):
        if not regions[i]: continue
        im = regions[i].copy()
        w,h = im.size
        ratio = w/h
        tr = tw/th
        if abs((tr-ratio)/ratio)*100 <=10:
            im = im.resize((tw,th), PILImage.Resampling.LANCZOS)
        else:
            if ratio>tr:
                nw = int(h*tr)
                l = (w-nw)//2
                im = im.crop((l,0,l+nw,h))
            else:
                nh = int(w/tr)
                t = (h-nh)//2
                im = im.crop((0,t,w,t+nh))
            im = im.resize((tw,th), PILImage.Resampling.LANCZOS)
        canvas.paste(im,(x,y))
    
    border = 76
    final = PILImage.new('RGB', (canvas.width+border*2, canvas.height+border*2), 'white')
    final.paste(canvas,(border,border))
    return final

@app.route('/generate_preview', methods=['POST'])
def gen_preview():
    img = create_final_image()
    if not img: return jsonify(success=False, error="无图片")
    w,h = img.size
    if w>1500:
        nh = int(h*(1500/w))
        img = img.resize((1500,nh), PILImage.Resampling.LANCZOS)
    return jsonify(success=True, src=pil_to_base64(img))

@app.route('/save_image', methods=['POST'])
def save_image():
    img = create_final_image()
    if not img: return jsonify(success=False, error="无图片")
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(PROGRAM_DIR, f"拼合结果_{now}.jpg")
    img.save(path, quality=95)
    return jsonify(success=True, path=path, src=pil_to_base64(img))

# ==================== 启动 ====================
if __name__ == '__main__':
    print("图片拼合工具启动：http://127.0.0.1:8081")
    threading.Timer(1, lambda: webbrowser.open('http://127.0.0.1:8081')).start()
    app.run(host='127.0.0.1', port=8081, debug=False, use_reloader=False)