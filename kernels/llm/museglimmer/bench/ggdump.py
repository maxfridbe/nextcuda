# ggdump.py: list a GGUF's tensors (name, type, dims, file offset, bytes), or dump one tensor's blocks to a file
# usage: python3 ggdump.py MODEL.gguf [TENSOR OUT.bin]
import struct, sys
SZ={0:(1,4),1:(1,2),30:(1,2),2:(32,18),8:(32,34),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),16:(256,66),17:(256,74),18:(256,98),21:(256,110),22:(256,82),23:(256,136)}
def rd(f,fmt):
    return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))
def rstr(f):
    n,=rd(f,'Q'); return f.read(n).decode('utf8','replace')
def rval(f,t):
    m={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    if t in m: return rd(f,m[t])[0]
    if t==8: return rstr(f)
    if t==9:
        at,n=rd(f,'IQ'); return [rval(f,at) for _ in range(n)]
def read(path):
    f=open(path,'rb'); assert f.read(4)==b'GGUF'
    v,nt,nk=rd(f,'IQQ'); kv={}
    for _ in range(nk):
        k=rstr(f); t,=rd(f,'I'); kv[k]=rval(f,t)
    ts=[]
    for _ in range(nt):
        n=rstr(f); nd,=rd(f,'I'); dims=rd(f,'Q'*nd); t,o=rd(f,'IQ'); ts.append((n,t,dims,o))
    al=kv.get('general.alignment',32); pos=f.tell(); base=(pos+al-1)//al*al
    out=[]
    for n,t,dims,o in ts:
        ne=1
        for d in dims: ne*=d
        qk,b=SZ[t]; out.append((n,t,dims,base+o,ne//qk*b))
    return kv,out
if __name__=='__main__':
    kv,ts=read(sys.argv[1])
    if len(sys.argv)==2:
        for n,t,d,o,b in ts: print(n,t,list(d),o,b)
    else:
        name,dst=sys.argv[2],sys.argv[3]
        for n,t,d,o,b in ts:
            if n==name:
                f=open(sys.argv[1],'rb'); f.seek(o); open(dst,'wb').write(f.read(b)); print(n,t,list(d),b); break
