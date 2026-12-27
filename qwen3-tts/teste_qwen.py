import torch, soundfile as sf, time, json, hashlib
from pathlib import Path
from qwen_tts import Qwen3TTSModel
out=Path.home()/"workspace/automacoes/setor-voz/teste-identidade-2026-12-18"
ref=str(Path.home()/"workspace/automacoes/setor-voz/amostras-naturalidade/ref-v3-fala.wav")
frase="Olha esse apoio pra flexão. Pegada acolchoada, firme no chão."
t0=time.time()
model=Qwen3TTSModel.from_pretrained(str(Path.home()/"workspace/github-tools/qwen3-tts/model-0.6b-base"),device_map="cpu",dtype=torch.bfloat16,attn_implementation="eager")
print("load_s",round(time.time()-t0,1),flush=True)
prompt=model.create_voice_clone_prompt(ref_audio=ref,x_vector_only_mode=True)
res=[]
for i in range(1,4):
    torch.manual_seed(20261218)
    t=time.time()
    wavs,sr=model.generate_voice_clone(text=frase,language="Portuguese",voice_clone_prompt=prompt)
    a=wavs[0]
    nome=f"qwen06-com-semente-{i}.wav"
    sf.write(out/nome,a,sr)
    res.append({"arquivo":nome,"dur_s":round(len(a)/sr,3),"gen_s":round(time.time()-t,1),"sr":sr,"md5":hashlib.md5(a.tobytes()).hexdigest()[:12]})
    print(res[-1],flush=True)
(out/"qwen-seed.json").write_text(json.dumps(res,indent=1))
print("FIM")
