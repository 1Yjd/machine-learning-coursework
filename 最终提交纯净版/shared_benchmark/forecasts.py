from torch import nn


class TemporalForecast(nn.Module):
    def __init__(self,core):
        super().__init__()
        self.core=core

    def forward(self,x):
        return self.core.predict_temporal(x)


class TimeFreqMix(nn.Module):
    def __init__(self,core,anchor,weights):
        super().__init__()
        self.core=core
        self.anchor=anchor
        self.wt,self.ws=weights

    def forward(self,x):
        if self.wt == 1.0:
            return self.core.predict_temporal(x)
        if self.ws == 1.0:
            return self.core.predict_spectral(x)
        a=self.anchor(x)
        y=a
        if self.wt:
            y=y+self.wt*(self.core.predict_temporal(x)-a)
        if self.ws:
            y=y+self.ws*(self.core.predict_spectral(x)-a)
        return y
