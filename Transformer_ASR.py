import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import math

#声学前端处理
class Frontend(nn.Module):
    def __init__(self, Sample_rate=16000, N_mel=80):
        super().__init__()
        self.mel_transform=torchaudio.transforms.MelSpectrogram(
            sample_rate=Sample_rate,n_fft=400,hop_length=160,n_mels=N_mel
        )   #输入采样率、STFT点数、步进、梅尔滤波器组数--输出[channels,n_mel,time]
        self.amplitude2db=torchaudio.transforms.AmplitudeToDB() #梅尔时频纵坐标log化

    def forward(self,input_wave):
        mel_spec=self.mel_transform(input_wave)
        log_mel=self.amplitude2db(mel_spec).transpose(-1,-2)
        return log_mel
    
#绝对位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_m=256, max_len=5000):
        super().__init__()
        pe=torch.zeros(max_len,d_m)  #初始化PE

        #生成[time,1]pos矩阵
        position=torch.arange(0,max_len,dtype=torch.float32).unsqueeze(1)  

        #生成[1，d_m/2]梯度频率矩阵
        div_term=torch.exp(torch.arange(0,d_m,2).float()*(-math.log(10000.0) / d_m))  

        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)

        #将pe定义为不可训练参量
        self.register_buffer('pe',pe.unsqueeze(0))  

    def forward(self,x):
        #按照x的帧数向上叠加p
        return x+self.pe[:, :x.size(1), :]    
    
#MHA多头注意力
class MultiheadAttention(nn.Module):
    def __init__(self, d_m=256, n_heads=8):
        super().__init__()
        #判断维度是头数整倍数
        assert d_m % n_heads==0  
        self.d_m=d_m
        self.n_heads=n_heads
        self.d_k=d_m//n_heads
        
        self.wq=nn.Linear(d_m,d_m)
        self.wk=nn.Linear(d_m,d_m)
        self.wv=nn.Linear(d_m,d_m)
        self.wo=nn.Linear(d_m,d_m)

    def forward(self,q,k,v,mask=None):
        batch_size=q.size(0)

        Q=self.wq(q).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)
        K=self.wq(k).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)
        V=self.wq(v).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)

        score=torch.matmul(Q,K.transpose(-1,-2))
        score=score/math.sqrt(self.d_k)
        
        # 有Mask则掩膜处理
        if mask is not None:
            score=score.masked_fill(mask==0,float('-inf'))
        
        attention=F.softmax(score)
        output=torch.matmul(attention,V)
        # 多头输出转换为单头输出 contiguous改变内存
        output=output.transpose(1,2).contiguous().view(batch_size,-1,self.d_m)
        output=self.wo(output)

        return output
    
# 前馈神经网络FFN
class FeedForward(nn.Module):
    def __init__(self, d_m=256,d_ff=1024):
        super().__init__()
        self.linear1=nn.Linear(d_m,d_ff)
        self.linear2=nn.Linear(d_ff,d_m)
        self.ReLU=nn.ReLU()

    def forward(self,x):
        # 升维->激活函数->降维
        x=self.linear1(x)
        x=self.ReLU(x)
        x=self.linear2(x)
        return x
    
#Encoder Layer
class EncoderLayer(nn.Module):
    def __init__(self, d_m=256, n_heads=8,d_ff=1024):
        super().__init__()
        self.MHSA=MultiheadAttention(d_m,n_heads)
        self.FFN=FeedForward(d_m,d_ff)
        self.LN1=nn.LayerNorm(d_m)
        self.LN2=nn.LayerNorm(d_m)

    def forward(self,x):
        # 自注意力+残差
        atten_output=self.MHSA(q=x,k=x,v=x)
        x=self.LN1(x+atten_output)

        # FFN+残差
        ffn_output=self.FFN(x)
        x=self.LN2(x+ffn_output)

        return x

# Encoder Layer堆叠
class ASREncoder(nn.Module):
    def __init__(self, input_dim=80, d_m=256, n_heads=8, n_layers=6):
        super().__init__()
        self.input_linear=nn.Linear(input_dim,d_m)
        self.pe=PositionalEncoding(d_m)

        self.layers=nn.ModuleList([EncoderLayer(d_m,n_heads,n_heads) for _ in range(n_layers)])

    def forward(self,log_mel_spec):
        x=self.input_linear(log_mel_spec)
        x=self.pe(x)

        for layer in self.layers:
            x=layer(x)
        
        return x
    
# Decoder Layer
class DecoderLayer(nn.Module):
    def __init__(self, d_m=256, n_heads=8, d_ff=1024):
        super().__init__()
        self.masked_SA=MultiheadAttention(d_m,n_heads)
        self.CA=MultiheadAttention(d_m,n_heads)
        self.FFN=FeedForward(d_m,d_ff)

        self.LN1=nn.LayerNorm(d_m)
        self.LN2=nn.LayerNorm(d_m)
        self.LN3=nn.LayerNorm(d_m)

    def forward(self,x,encoder_memory,tgt_mask=None):
        atten_output=self.masked_SA(q=x,k=x,v=x,mask=tgt_mask)
        x=self.LN1(x+atten_output)

        cross_output=self.CA(q=x,k=encoder_memory,v=encoder_memory)
        x=self.LN2(x+cross_output)

        ffn_output=self.FFN(x)
        x=self.LN3(x+ffn_output)
        return x
    
# Decoder Layer堆叠
class ASRDecoder(nn.Module):
    def __init__(self, vocab_size=5000, d_m=256, n_heads=8, n_layers=6):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,d_m)
        self.pe=PositionalEncoding(d_m)
        self.layers=nn.ModuleList([DecoderLayer(d_m,n_heads) for _ in range(n_layers)])
        self.output_linear=nn.Linear(d_m,vocab_size)

    def generate_causal_mask(self,sz):
        # 下三角矩阵生成
        mask=torch.tril(torch.ones((sz,sz),dtype=torch.bool))
        mask=mask.unsqueeze(0).unsqueeze(0)
        return mask

    def forward(self,tgt_tokens,encoder_memory):
        x=self.embedding(tgt_tokens)
        x=self.pe(x)

        causal_mask=self.generate_causal_mask(x.size(1)).to(x.device)

        for layer in self.layers:
            x=layer(x,encoder_memory,causal_mask)

        logits=self.output_linear(x)
        return logits
    
# ASR系统拼装
class ASREngine(nn.Module):
    def __init__(self, vocab_size=5000):
        super().__init__()
        self.frontend=Frontend()
        self.encoder=ASREncoder()
        self.decoder=ASRDecoder(vocab_size=vocab_size)

    @torch.no_grad()
    def generate(self,waveform,start_token_id=1,end_token_id=2,max_len=30):
        log_mel=self.frontend(waveform)
        memory=self.encoder(log_mel)

        device=waveform.device
        tgt_tokens=torch.tensor([[start_token_id]], dtype=torch.long, device=device)

        generate_seq=[]
        for step in range(max_len):
            logits=self.decoder(tgt_tokens,memory)
            next_token_logits=logits[:,-1,:]
            next_token_id=torch.argmax(next_token_logits,dim=-1)
            generate_seq.append(next_token_id.item())

            if next_token_id.item() == end_token_id:
                break

            tgt_tokens=torch.cat([tgt_tokens, next_token_id.unsqueeze(0)],dim=1)

        return generate_seq
    

if __name__ == "__main__":
    vocab = {1: "<|start|>", 2: "<|end|>", 3: "一", 4: "二", 5: "三", 6: "四", 7: "引", 8: "擎", 9: "测", 10: "试"}
    rand_waveform=torch.randn(1,32000)

    model = ASREngine(vocab_size=11)
    output_tokens = model.generate(rand_waveform,start_token_id=1,end_token_id=2,max_len=10)

    text_result=[vocab.get(idx,f"未知字_{idx}") for idx in output_tokens]
    print(f"{''.join(text_result)}")