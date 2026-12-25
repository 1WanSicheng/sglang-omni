"""Exercise the queue gate on one isolated server. Each trial starts with a new page."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import httpx
from playwright.async_api import async_playwright
import real_mixed
from gateway import config
url="http://127.0.0.1:29643/v1"
model="Qwen/Qwen3-VL-8B-Instruct"
config.settings=config.Settings(executor_base_url=url,vision_base_url=url,executor_model=model,vision_model=model,max_steps=3,draft_steps=False)
import shared_run
from gateway.session import routing
from gateway.executor.tabs import Tabs

async def trial(browser,client,mode,target,rep):
    context=await browser.new_context(viewport=shared_run.VIEWPORT,offline=True)
    page=await context.new_page()
    await page.set_content(shared_run.PAGE+real_mixed.PAGE_KEYS)
    session=shared_run.Session()
    session.tabs=Tabs([page])
    events=[]
    async def trace_body(request):
        if request.method!="POST":return
        vision=b"data:image/" in request.content
        async def trace(name,info):
            if name.endswith(".send_request_body.complete"):
                events.append({"model":"vision" if vision else "router","early":not session.samples["route_ms"]})
        request.extensions["trace"]=trace
    session.http.event_hooks["request"].append(trace_body)
    samples=[]
    async def check(response):
        if response.request.url.path.endswith("/loads"):
            await response.aread()
            samples.append(response.json()["loads"][0]["num_waiting_reqs"])
    session.http.event_hooks["response"].append(check)
    async def background(i):
        response=await client.post(url+"/completions",json=dict(model=model,prompt=f"Sequence {i}. Count from 1 to 100 in words. One, two, three,",max_tokens=64,ignore_eos=True,temperature=0))
        response.raise_for_status()
        return response.json()["usage"]["completion_tokens"]
    jobs = [asyncio.create_task(background(i)) for i in range(36)]
    try:
        for _ in range(140):
            load=(await client.get(url+"/loads")).json()["loads"][0]
            if load["num_waiting_reqs"]>0 and load["num_running_reqs"]>=30:
                break
            await asyncio.sleep(0.012)
        else:
            raise RuntimeError("could not establish queue")
        with patch.object(routing,"SPECULATE",mode!="off"),patch.object(routing,"ADAPTIVE_SPECULATION",mode=="adaptive"):
            text="Press the Tab key now." if target=="key" else "Click the Amber button once."
            start=time.perf_counter()
            session.start_text(text,start)
            await asyncio.wait_for(session.pending,30)
            total=round(1000*(time.perf_counter()-start),2)
            keys,picks=await page.evaluate("() => [window.keys,window.allClicks]")
            ok=(keys,picks)==((["Tab"],[]) if target=="key" else ([],["Amber"]))
            first=session.samples["speech_end_to_first_action_ms"]
            data={"rep":rep,"mode":mode,"target":target,"route":session.route,"status":session.terminal,"correct":ok and session.terminal=="completed","first_ms":round(first[0],2) if first else None,"total_ms":total,"waiting":load["num_waiting_reqs"],"running":load["num_running_reqs"],"adaptive_waiting":samples,"events":events}
    finally:
        completed=await asyncio.gather(*jobs,return_exceptions=True)
        await session.http.aclose()
        await context.close()
    assert all(isinstance(c,int) for c in completed), str(completed)[:400]
    data["background_tokens"]=sum(completed)
    print(json.dumps(data),flush=True)

async def main():
    async with async_playwright() as pw,httpx.AsyncClient(timeout=30,trust_env=False) as client:
        browser=await pw.chromium.launch()
        try:
            for rep,order in enumerate((("speculate","adaptive"),("adaptive","speculate"))):
                for target in ("key","look"):
                    for mode in order:
                        await trial(browser,client,mode,target,rep)
        finally:
            await browser.close()
asyncio.run(main())
