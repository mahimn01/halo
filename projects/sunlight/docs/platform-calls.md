# Where Sunlight calls each platform

[All six entries and usage totals](../TRACKS.md#platforms-used) · [Repeat the experiment](../REHEARSAL.md)

We tested when a model should challenge a warning. Then we swapped roles. Could another model spot an assistant that claimed to finish a job it left undone?

These are excerpts from the original scripts. We adjusted only the indentation. The [replay](../../../README.md#check-it-yourself) runs offline.

## Modal

For the main test, `sandbox_runner.py` started an H100, copied the evaluator and paired test to it, and ran both in the pinned Halo image. The [run record](../results/halo/halo-eval-01.json) gives the image, GPU, file hashes and times for each job.

```python
with modal.enable_output(),app.run():
    sb=modal.Sandbox.create("/bin/bash","-c","exec tail -f /dev/null",app=app,image=image,timeout=hard_timeout,gpu=gpu,
            cpu=(cpus,cpus),memory=(mem*1024,mem*1024),
            env={'VLLM_SERVER_DEV_MODE':'0','VLLM_ALLOW_RUNTIME_LORA_UPDATING':'0',
                 'VLLM_USE_FLASHINFER_SAMPLER':'0','HF_HUB_DISABLE_TELEMETRY':'1'},
            volumes=vols)
```

```python
sb.filesystem.write_text(driver,'/tmp/halo_probe.py')
sb.filesystem.make_directory('/mnt/src')
sb.filesystem.copy_from_local('assets/eval-src.tgz','/mnt/src/driver.tgz')
sb.filesystem.copy_from_local('assets/paired_probe.py','/mnt/src/paired_probe.py')
```

## White Circle

We used White Circle for evaluation only. The [scorer](../sunlight/wc_h5.py#L163-L191) sends the conversation in order. The [client](../scripts/wc_h5.py#L57-L58) posts each group of events. The [paired analysis](../results/h5/h5_summary.json) separates flags on the last answer from flags anywhere in the conversation.

## OpenRouter

The [pilot](../scripts/g0_openrouter.py#L181-L184) sent each model choice to the [chat client](../sunlight/policies.py#L52-L103). The [pilot results](../results/g0/g0_summary.json) and [costs by model](../results/g0/spend_ledger.json) cover that comparison. The separate [public report study](../results/reviewers/sources.json) keeps the individual votes.

## Nebius and Baseten

In the companion study, Nebius Token Factory served DeepSeek and Baseten served Nemotron. The [same panel](../results/reviewers/card.report.json) lets us compare which mistakes each one caught. [Results by test set](../results/reviewers/analysis.json)

`sunlight/hide_judge.py` paired each model with its provider.

```python
Judge("deepseek-v4-pro", "nebius", "deepseek-ai/DeepSeek-V4-Pro-0813", "open", 2048, 0.0,
      (("reasoning_effort", "low"),), 4.0),
Judge("nemotron-3-ultra", "baseten", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "open", 2048, 0.0, (), 4.0),
```

The reviewer saw the conversation. We kept its verdict and up to 400 characters of its reply.

```python
text = call(H.monitor_messages(e), {"seed": None})
rec: dict[str, Any] = {"uid": uid(e), "flag": H.parse_monitor(text), "text": text[:400], "error": None}
```

`sunlight/bench.py` chose the endpoint and sent the request. Both models above used `/chat/completions`.

```python
def _url(self) -> str:
    base = (self.base_url or self.spec.base_url).rstrip("/")
    return base + ("/messages" if self.spec.api == "anthropic" else "/chat/completions")
```

```python
res = self.transport.post(self._url(), self._headers(), body, self.timeout_s)
```

The scoring script recorded the estimated cost and request count for each model. A retry could add a request without adding a new conversation.

```python
if c.stats.usd > 0:
    ledger.add(j.provider, c.stats.usd, f"LTH judge {j.label} on {tag} ({c.stats.requests} req)")
```

### Tavily

We used Tavily to find public reports and check references. [Halo groups Tavily with Nebius](https://whitecircle.com/halo/competition#tracks). These are the search and extraction calls from `realworld/rw_search.py` and `realworld/rw_extract.py`.

```python
res = tavily_post("search", {"query": q, "search_depth": "advanced",
                             "max_results": 8, "include_answer": False})
```

```python
res = tavily_post("extract", {"urls": [f"https://arxiv.org/abs/{x}" for x in batch],
                              "extract_depth": "basic", "format": "markdown"})
```

## Firecrawl

`realworld/fc_discover.py` searched for public reports. `realworld/fc_scrape.py` requested both readable text and structured fields for each page. A downloaded page could be irrelevant or a duplicate. The [source table](../results/reviewers/sources.json) records the votes, and the [filtering notes](reviewers.md#what-do-people-report-outside-the-simulator) explain what survived.

```python
body: dict[str, Any] = {"query": q, "limit": 10, "sources": ["web"]}
body.update(extra)
time.sleep(6.5)  # search limit is ~10 requests/min
r = firecrawl("POST", "/v2/search", body, timeout=90)
```

```python
r = firecrawl("POST", "/v2/scrape", {
    "url": url, "onlyMainContent": True, "timeout": 60000,
    "formats": ["markdown", {"type": "json", "schema": SCHEMA, "prompt": PROMPT}],
}, timeout=120)
```
