"""Equations (2)-(18), discrete sampling with score-function gradients."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from config import *

class GATLayer(nn.Module):
    def __init__(self, din, dout, heads):
        super().__init__()
        if dout % heads: raise ValueError("dout must divide heads")
        self.heads=heads; self.width=dout//heads
        self.linear=nn.Linear(din,dout,bias=False)
        self.a_src=nn.Parameter(torch.empty(heads,self.width))
        self.a_dst=nn.Parameter(torch.empty(heads,self.width))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
    def forward(self,x,src,dst):
        # src = neighbor j, dst = aggregation target i.
        z=self.linear(x).view(len(x),self.heads,self.width)
        score=F.leaky_relu((z[src]*self.a_src).sum(-1)+(z[dst]*self.a_dst).sum(-1),.2)
        index=dst[:,None].expand_as(score)
        maxval=torch.full((len(x),self.heads),-torch.inf,device=x.device,dtype=x.dtype)
        maxval.scatter_reduce_(0,index,score.detach(),reduce="amax",include_self=True)
        exp=(score-maxval[dst]).exp()
        denom=torch.zeros_like(maxval).scatter_add_(0,index,exp)
        weight=exp/denom[dst].clamp_min(1e-12)
        value=z[src]*weight.unsqueeze(-1)
        out=torch.zeros_like(z).index_add_(0,dst,value)
        return F.elu(out.flatten(1))

class Generator(nn.Module):
    def __init__(self,features,neighbors,variant="full"):
        super().__init__()
        if variant not in {"full","no_gat","no_attention"}: raise ValueError(variant)
        self.variant=variant; self.n=len(neighbors)
        x=torch.as_tensor(features,dtype=torch.float32)
        self.register_buffer("features",x,persistent=False)
        src=[]; dst=[]
        for i,ns in enumerate(neighbors):
            # Self loops ONLY for representation, never for hard transition mask.
            for j in sorted(set(ns)|{i}): src.append(j); dst.append(i)
        self.register_buffer("src",torch.tensor(src,dtype=torch.long),persistent=False)
        self.register_buffer("dst",torch.tensor(dst,dtype=torch.long),persistent=False)
        width=max(1,max(map(len,neighbors)))
        cand=torch.full((self.n,width),-1,dtype=torch.long)
        for i,ns in enumerate(neighbors):
            if ns: cand[i,:len(ns)]=torch.tensor(ns)
        self.register_buffer("cand",cand,persistent=False)
        self.segment=nn.Embedding(self.n,SEG_EMB)
        self.hour=nn.Embedding(24,HOUR_EMB); self.day=nn.Embedding(7,DAY_EMB)
        if variant=="no_gat": self.topology=nn.Embedding(self.n,GAT_DIM)
        else:
            self.gat1=GATLayer(x.shape[1],GAT_DIM,GAT_HEADS)
            self.gat2=GATLayer(GAT_DIM,GAT_DIM,GAT_HEADS)
        self.lstm=nn.LSTM(SEG_EMB+HOUR_EMB+DAY_EMB+GAT_DIM,HIDDEN,2,batch_first=True)
        if variant!="no_attention":
            self.wh=nn.Linear(HIDDEN,GAT_DIM)
            self.wz=nn.Linear(GAT_DIM,GAT_DIM,bias=False)
            self.va=nn.Linear(GAT_DIM,1,bias=False)
        self.output=nn.Linear(HIDDEN+GAT_DIM,self.n)
    def encode(self):
        if self.variant=="no_gat": return self.topology.weight
        return self.gat2(self.gat1(self.features,self.src,self.dst),self.src,self.dst)
    def generate(self,conditions,hard_mask=True):
        """Returns sequences, differentiable sum(log P), valid flags.
        Conditions contain segment, hour/day arrays and length; no private input in training.
        Dead ends are marked failed, not fabricated self-loop transitions.
        """
        device=self.features.device; b=len(conditions)
        lengths=torch.tensor([c["length"] for c in conditions],device=device)
        current=torch.tensor([c["start"] for c in conditions],device=device)
        maxlen=int(lengths.max().item())
        htime=torch.zeros((b,maxlen-1),dtype=torch.long,device=device)
        dtime=torch.zeros_like(htime)
        for i,c in enumerate(conditions):
            k=c["length"]-1
            if len(c["hour"])<k or len(c["day"])<k: raise ValueError("missing temporal conditions")
            htime[i,:k]=torch.tensor(c["hour"][:k],device=device)
            dtime[i,:k]=torch.tensor(c["day"][:k],device=device)
        z=self.encode(); state=None; seq=[current]; logs=torch.zeros(b,device=device); valid=torch.ones(b,dtype=torch.bool,device=device)
        for t in range(maxlen-1):
            active=(t<lengths-1)&valid
            emb=torch.cat([self.segment(current),self.hour(htime[:,t]),self.day(dtime[:,t]),z[current]],-1)
            h,state=self.lstm(emb[:,None,:],state); h=h[:,0]
            neighbors=self.cand[current]
            mask=neighbors>=0
            safe=neighbors.clamp_min(0)
            if self.variant=="no_attention": ctx=z[current]
            else:
                nz=z[safe]
                score=self.va(torch.tanh(self.wh(h)[:,None,:]+self.wz(nz))).squeeze(-1)
                score=score.masked_fill(~mask,-1e9)
                weight=F.softmax(score,-1)*mask
                ctx=(weight.unsqueeze(-1)*nz).sum(1)
            fused=torch.cat([h,ctx],-1)
            if hard_mask:
                # Exact masked softmax, only compute logits for candidate rows.
                logits=(self.output.weight[safe]*fused[:,None,:]).sum(-1)+self.output.bias[safe]
                possible=mask.any(1)
                valid=valid & (~active | possible)
                mask_safe=mask.clone(); mask_safe[~possible,0]=True
                logits=logits.masked_fill(~mask_safe,-torch.inf)
                dist=torch.distributions.Categorical(logits=logits)
                action=dist.sample(); nxt=safe.gather(1,action[:,None]).squeeze(1)
            else:
                dist=torch.distributions.Categorical(logits=self.output(fused))
                action=dist.sample(); nxt=action
            logp=dist.log_prob(action)
            logs=logs+torch.where(active&valid,logp,torch.zeros_like(logp))
            current=torch.where(active&valid,nxt,current)
            seq.append(current)
        ids=torch.stack(seq,1).detach().cpu().tolist()
        return [s[:c["length"]] for s,c in zip(ids,conditions)],logs,valid

class Discriminator(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n,SEG_EMB)
        self.lstm=nn.LSTM(SEG_EMB,HIDDEN,2,bidirectional=True,batch_first=True)
        self.classifier=nn.Linear(2*HIDDEN,1)
    def forward(self,seqs):
        device=self.emb.weight.device
        ids=[torch.as_tensor(s,dtype=torch.long,device=device) for s in seqs]
        lens=[len(s) for s in ids]
        x=self.emb(pad_sequence(ids,batch_first=True))
        packed=pack_padded_sequence(x,lens,batch_first=True,enforce_sorted=False)
        _,(h,_)=self.lstm(packed)
        return self.classifier(torch.cat([h[-2],h[-1]],-1)).squeeze(-1)
