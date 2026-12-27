"""Experimental, opt-in Glimmer 1.5 text request setup for an M5 Ultra process.

Configure the environment only in the fork's dedicated server process. One prior text and its count may remain in process memory. Policy verification lives in the
native worker. Defaults are independently overridden by each explicit field.
"""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor


def enabled():
    return os.environ.get("MUSE_M5_PROFILE") == "stable"


def defaults(req):
    values = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    selected = {k: v for k, v in values.items() if getattr(req, k) is None}
    kw = req.chat_template_kwargs or {}
    if all(x is None for x in (
        req.reasoning_effort,
        (req.reasoning or {}).get("effort"),
        kw.get("reasoning_effort"),
        kw.get("reasoning_strength"),
    )):
        selected["reasoning_effort"] = "xhigh"
    return req.model_copy(update=selected) if selected else req


class PromptLengths:
    """Own an immutable tokenizer for counting, outside the HTTP event loop."""

    def __init__(self, tokenizer):
        from tokenizers import Tokenizer

        self.backend = tokenizer
        self.encoder = Tokenizer.from_str(tokenizer.to_str())
        self.encoder.encode_special_tokens = tokenizer.encode_special_tokens
        self.splittable = check_backend(tokenizer)
        from threading import Lock
        self._lock=Lock()
        self._active_counts={}
        self.executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="muse-count")
        self.pending = 0

    def _count(self, text):
        if self.splittable and not self.encoder.padding and not self.encoder.truncation and 2048<=len(text)<=8388608:
            previous=getattr(self,'_turbo_recent',None)
            offset=0
            if previous is not None and previous[0]==text:
                return previous[2]
            exact=None
            # The pinned byte-BPE tokenizer has isolated pre-tokens.
            # Recompute lengths for both suffixes; the offset cancels.
            exact = None
            if (previous is not None and previous[1] == offset and type(previous[2]) is int
                    and min(len(text), len(previous[0])) >= 16384):
                old = previous[0]
                last = min(len(old), len(text))
                lower = max(len(old), len(text))
                lower -= min(lower // 4, 65536)
                for delta in (128, 1024, 8192, 32768, 65535):
                    end = last - delta
                    if end <= lower:
                        break
                    cut = text.rfind("\n", max(lower, end - 16384), end) + 1
                    if cut <= lower or not old.startswith(text[:cut]):
                        continue
                    if not all(("A" <= c <= "Z" or "a" <= c <= "z" or "0" <= c <= "9"
                                or "\u3041" <= c <= "\u3096" or "\u30a1" <= c <= "\u30fa"
                                or "\u4e00" <= c <= "\u9fa5") for c in (old[cut], text[cut])):
                        continue
                    before = self._whole(old[cut:])
                    after = self._whole(text[cut:])
                    if (type(before) is int and type(after) is int
                            and previous[2] - offset > before > 0 and after > 0):
                        pass
                        exact = previous[2] - before + after
                    break
            if exact is None:
                exact=shared_count(self,text)
            self._turbo_recent=(text,0,exact)
            return exact
        return shared_count(self,text)

    def _whole(self, text):
        if self.splittable and len(text)>=196608 and not self.encoder.padding and not self.encoder.truncation:
            pieces=divide_lines(text)
            return sum(map(len,self.encoder.encode_batch_fast(pieces, add_special_tokens=False)))
        (representation,) = self.encoder.encode_batch_fast([text], add_special_tokens=False)
        return len(representation)

    async def first_wave(self, text):
        # No delay on an isolated call. In an existing wave, co-submit up to
        # six newly counted prompts. The first ready one can wait up to 12ms.
        loop = asyncio.get_running_loop()
        if not self.pending:
            self.event = asyncio.Event()
            self.ready = 0
            self.timer = None
        gate = self.event
        self.pending += 1
        try:
            n = await loop.run_in_executor(self.executor, self._count, text)
            if not gate.is_set():
                self.ready += 1
                if self.ready >= min(6, self.pending):
                    gate.set()
                elif self.timer is None:
                    self.timer = loop.call_later(0.012, gate.set)
                await gate.wait()
            return n
        finally:
            self.pending -= 1
            if not self.pending and self.timer is not None:
                self.timer.cancel()
                self.timer = None


async def prompt_count(chat, prompt):
    backend = getattr(getattr(chat._template, "_hf", None), "backend_tokenizer", None)
    if (not enabled() or prompt.text is None or prompt.segments is not None or
            backend is None or backend.truncation or backend.padding):
        return chat._count_prompt_tokens(prompt)
    pool = getattr(chat, "_m5_counts", None)
    if pool is None or pool.backend is not backend:
        pool = chat._m5_counts = PromptLengths(backend)
    return await pool.first_wave(prompt.text) + chat._prompt_token_offset


from hashlib import sha256
import json

# Backend identity includes added tokens and all preprocessing rules.
BACKEND = "7ca7bd18015536698dfdf8bc372502d1d9325071ecd18613b9dae533277d328e"

def check_backend(tokenizer):
    if tokenizer is None or tokenizer.padding or tokenizer.truncation:return False
    data=tokenizer.to_str()
    if sha256(data.encode()).hexdigest()!=BACKEND:return False
    # No normalizer or prefix expansion. The isolated split consumes the
    # original bytes once and ByteLevel maps each byte to one symbol. BPE
    # can only combine these. All added tokens consume a nonempty span.
    spec=json.loads(data)
    split,byte=spec['pre_tokenizer']['pretokenizers']
    m=spec['model']
    return (spec['normalizer'] is None and m['type']=='BPE' and not m['byte_fallback']
            and not m['continuing_subword_prefix'] and not m['end_of_word_suffix']
            and not m['dropout'] and split['type']=='Split' and split['behavior']=='Isolated'
            and byte['type']=='ByteLevel' and not byte['add_prefix_space']
            and all(x['content'] for x in spec['added_tokens']))

def bound(text,offset,requested,limit):
    if type(text) is not str or not text or not 0<=offset<=16:return None
    if type(requested) is not int or requested<=0 or limit<=0:return None
    try:n=len(text.encode('utf-8'))+offset
    except UnicodeError:return None
    return n if n+requested<=limit else None


def already_fits(chat, prompt, req):
    # This release constructs its tokenizer once at startup. Never use
    # this shortcut with a replaceable vocabulary or per-request tokenizer.
    if (not enabled() or prompt.text is None or prompt.segments is not None):
        return False
    n=req.resolved_max_tokens()
    if type(n) is not int:return False
    if chat._uses_default_max_tokens(req):
        cap=chat._default_max_tokens
        if type(cap) is not int or cap<1:return False
        n=max(cap,n)
    amount=bound(prompt.text,chat._prompt_token_offset,max(n,1),chat._max_context)
    if amount is None:
        return False
    backend = getattr(getattr(chat._template, "_hf", None), "backend_tokenizer", None)
    if backend is None or backend.padding or backend.truncation:
        return False
    cached = getattr(chat, "_m5_static", (None, False))
    if cached[0] is not backend:
        cached = (backend, check_backend(backend))
        chat._m5_static = cached
    return cached[1]


def divide_lines(text,parts=8,minimum=196608):
    if len(text)<minimum or len(text)<parts*8:return [text]
    sz=len(text)//parts
    offsets=[0]
    for i in range(1,parts):
        mid=i*sz
        lo,hi=mid-sz//3,mid+sz//3
        pos=text.find('\n',mid,hi)
        for attempts in range(16):
            if pos<0:break
            c=ord(text[pos+1])
            if (65<=c<=90 or 97<=c<=122 or 48<=c<=57 or
                    0x3041<=c<=0x3096 or 0x30a1<=c<=0x30fa or 0x4e00<=c<=0x9fa5):
                offsets.append(pos+1)
                break
            pos=text.find('\n',pos+1,hi)
        if len(offsets)!=i+1:return [text]
    offsets.append(len(text))
    return [text[a:b] for a,b in zip(offsets,offsets[1:])]


def safe_break(text,j):
    if j<1 or j>=len(text) or text[j-1]!='\n':return False
    c=ord(text[j])
    return (65<=c<=90 or 97<=c<=122 or 48<=c<=57 or
            0x3041<=c<=0x3096 or 0x30a1<=c<=0x30fa or 0x4e00<=c<=0x9fa5)

def shared_count(self,text):
    from concurrent.futures import Future
    if not self.splittable or len(text)<196608 or self.encoder.padding or self.encoder.truncation:
        return self._whole(text)
    future=None
    with self._lock:
        for prefix,other in self._active_counts.items():
            if safe_break(text,len(prefix)) and text.startswith(prefix):
                future=other
                break
        if future is None:
            for cut in range(len(text)-4096,len(text)-8192,-1):
                if safe_break(text,cut):break
            else:cut=0
            if cut:
                prefix=text[:cut]
                own=Future()
                self._active_counts[prefix]=own
    if future is None:
        if not cut:return self._whole(text)
        try:
            count=self._whole(prefix)
            own.set_result(count)
        except BaseException:
            own.set_result(None)
            raise
        finally:
            with self._lock:self._active_counts.pop(prefix)
    else:
        count=future.result()
        if count is None:return self._whole(text)
    return count+self._whole(text[len(prefix):])
