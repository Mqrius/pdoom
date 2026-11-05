"""Plain WAD reader (no code from the WAD runs; it is parsed as data)."""
import struct, numpy as np
class Wad:
    def __init__(s, path):
        s.b=open(path,'rb').read(); _,n,o=struct.unpack('<4sII',s.b[:12])
        s.d=[(s.b[o+16*i+8:o+16*i+16].rstrip(b'\0').decode('latin1').upper(),*struct.unpack('<II',s.b[o+16*i:o+16*i+8])) for i in range(n)]
        s.idx={}
        for i,(nm,_,_) in enumerate(s.d): s.idx[nm]=i
    def lump(s,nm,start=None):
        i=s.idx[nm] if start is None else next(j for j in range(start,len(s.d)) if s.d[j][0]==nm)
        _,p,z=s.d[i]; return s.b[p:p+z]
    def map(s,name):
        st=s.idx[name]; r=lambda n:s.lump(n,st)
        def sn(b): return b.rstrip(b'\0').decode('latin1').upper()
        V=[struct.unpack('<hh',r('VERTEXES')[i:i+4]) for i in range(0,len(r('VERTEXES')),4)]
        L=[struct.unpack('<7h',r('LINEDEFS')[i:i+14]) for i in range(0,len(r('LINEDEFS')),14)]
        D=[]
        for i in range(0,len(r('SIDEDEFS')),30):
            b=r('SIDEDEFS')[i:i+30]; x,y=struct.unpack('<hh',b[:4]); D.append(dict(x=x,y=y,up=sn(b[4:12]),lo=sn(b[12:20]),mid=sn(b[20:28]),sec=struct.unpack('<h',b[28:30])[0]))
        S=[]
        for i in range(0,len(r('SECTORS')),26):
            b=r('SECTORS')[i:i+26]; f,c=struct.unpack('<hh',b[:4]); S.append(dict(f=f,c=c,ft=sn(b[4:12]),ct=sn(b[12:20]),light=struct.unpack('<h',b[20:22])[0],special=struct.unpack('<h',b[22:24])[0],tag=struct.unpack('<h',b[24:26])[0]))
        T=[struct.unpack('<5h',r('THINGS')[i:i+10]) for i in range(0,len(r('THINGS')),10)]
        return dict(V=V,L=L,D=D,S=S,T=T)
    def palette(s): return np.frombuffer(s.lump('PLAYPAL')[:768],dtype=np.uint8).reshape(256,3)
    def flat(s,nm): return np.frombuffer(s.lump(nm)[:4096],dtype=np.uint8).reshape(64,64)
    def patch(s,nm):
        b=s.lump(nm); w,h,_,_=struct.unpack('<4h',b[:8]); o=struct.unpack(f'<{w}I',b[8:8+4*w]); im=-np.ones((h,w),int)
        for x in range(w):
            p=o[x]
            while b[p]!=255:
                t,n=b[p],b[p+1]; im[t:t+n,x]=list(b[p+3:p+3+n]); p+=n+4
        return im
    def patch_offsets(s,nm): return struct.unpack('<4h',s.lump(nm)[:8])   # width, height, left offset, top offset
    def textures(s):
        pn=s.lump('PNAMES'); n=struct.unpack('<I',pn[:4])[0]; names=[pn[4+8*i:12+8*i].rstrip(b'\0').decode('latin1').upper() for i in range(n)]
        tx={}
        for L in ('TEXTURE1','TEXTURE2'):
            if L not in s.idx: continue
            b=s.lump(L); c=struct.unpack('<I',b[:4])[0]
            for of in struct.unpack(f'<{c}I',b[4:4+4*c]):
                nm=b[of:of+8].rstrip(b'\0').decode('latin1').upper(); w,h=struct.unpack('<2h',b[of+12:of+16]); pc=struct.unpack('<h',b[of+20:of+22])[0]
                tx[nm]=(w,h,[struct.unpack('<3h',b[of+22+10*i:of+28+10*i]) for i in range(pc)])
        s._pn=names; return tx
    def texture(s,tx,nm):
        w,h,ps=tx[nm]; im=-np.ones((h,w),int)   # -1: no patch covers it (see-through)
        for ox,oy,pi in ps:
            try: p=s.patch(s._pn[pi])
            except Exception: continue
            for y in range(p.shape[0]):
                for x in range(p.shape[1]):
                    if p[y,x]>=0 and 0<=y+oy<h and 0<=x+ox<w: im[y+oy,x+ox]=p[y,x]
        return im
