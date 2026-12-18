#!/usr/bin/python3
import signal, subprocess, threading, time
stop=threading.Event()
def tier(t,c):
    if c>=86: return 2
    if t==2: return 1 if c<=82 else 2
    if c>=82: return 1
    if t==1 and c>78: return 1
    return 0
def smi(*args):
    return subprocess.check_output(['/usr/bin/nvidia-smi',*args],text=True,timeout=5).strip()
def main():
    for s in (signal.SIGINT,signal.SIGTERM):
        signal.signal(s,lambda *_:stop.set())
    nv=None
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu=pynvml.nvmlDeviceGetHandleByIndex(0)
        nv=pynvml
    except Exception:
        pass
    active=None
    try:
        while not stop.is_set():
            start=time.monotonic()
            try:
                temp=nv.nvmlDeviceGetTemperature(gpu,nv.NVML_TEMPERATURE_GPU) if nv else int(smi('--query-gpu=temperature.gpu','--format=csv,noheader,nounits'))
                if not 0<temp<130: raise ValueError(temp)
                target=tier(active,temp)
            except Exception:
                nv=None
                target,temp=2,'unknown'
            if active!=target:
                result=smi('-lgc',f'300,{(2500,2350,2200)[target]}')
                print(f'tier={target} temp={temp} {result}',flush=True)
                active=target
            stop.wait(max(0,start+1-time.monotonic()))
    finally:
        print(smi('-rgc'),flush=True)
        if nv: nv.nvmlShutdown()
if __name__=='__main__':main()
