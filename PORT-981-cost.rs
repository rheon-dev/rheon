// a hard window of N rows over k columns' mean-form moments (k(k+1)/2 packed): instructions a row
use std::collections::VecDeque; use std::hint::black_box;
struct Agg{w:f64,q:f64,n:u64,m:Vec<f64>,c:Vec<f64>}
fn agg(k:usize)->Agg{Agg{w:0.,q:0.,n:0,m:vec![0.;k],c:vec![0.;k*(k+1)/2]}}
#[inline(never)] fn learn(s:&mut Agg,x:&[f64],w:f64,d:&mut[f64]){let wn=s.w+w;let(a,b)=(s.w/wn,w/wn);let k=x.len();for i in 0..k{d[i]=x[i]-s.m[i];s.m[i]+=b*d[i];}let ab=a*b;let mut at=0;for i in 0..k{let t=ab*d[i];for(c,dj)in s.c[at..at+i+1].iter_mut().zip(&d[..i+1]){*c=a**c+t*dj;}at+=i+1;}s.w=wn;s.q+=w*w;s.n+=1;}
// (a, b) weights of the two sides and e of the between term: a c1 + b c2 + e d d'
#[inline(never)] fn mix(out:&mut Agg,a:f64,m1:&[f64],c1:&[f64],b:f64,m2:&[f64],c2:&[f64],e:f64,d:&mut[f64]){let k=m1.len();for i in 0..k{d[i]=m2[i]-m1[i];out.m[i]=m1[i]+b*d[i];}let mut at=0;for i in 0..k{let t=e*d[i];let r=at..at+i+1;for(((o,x),y),dj)in out.c[r.clone()].iter_mut().zip(&c1[r.clone()]).zip(&c2[r]).zip(&d[..i+1]){*o=a*x+b*y+t*dj;}at+=i+1;}}
struct R(u64);impl R{fn n(&mut self)->f64{self.0=self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);(self.0>>11)as f64/(1u64<<53)as f64-0.5}}
fn main(){let a:Vec<String>=std::env::args().collect();let k:usize=a[2].parse().unwrap();let n:usize=a[3].parse().unwrap();let rows:usize=a[4].parse().unwrap();
 let p=k*(k+1)/2;let slot=k+p+3;let mut r=R(1);let mut x=vec![0.;k];let mut d=vec![0.;k];let mut out=agg(k);let mut s=0.;
 match a[1].as_str(){
 "subtract"=>{let mut live=agg(k);let mut ring=vec![0.;slot*n];let(mut head,mut len)=(0,0);
  for _ in 0..rows{for v in x.iter_mut(){*v=r.n();}
   if len==n{head=(head+1)%n;len-=1;}
   if len>0{let o=&ring[head*slot..][..slot];let wl=live.w-o[0];let(ra,g)=(o[0]/wl,live.w/wl);out.w=wl;out.q=live.q-o[1];out.n=live.n-o[2]as u64;mix(&mut out,g,&live.m,&live.c,-ra,&o[3..3+k],&o[3+k..],-ra*g,&mut d);
     for i in 0..k{let q=i*(i+1)/2+i;if out.c[q]<=1e-14*(g*live.c[q]){out.c[q]=0.;}} s+=black_box(&out).c[p-1];}
   let at=(head+len)%n*slot;let t=&mut ring[at..at+slot];t[0]=live.w;t[1]=live.q;t[2]=live.n as f64;t[3..3+k].copy_from_slice(&live.m);t[3+k..].copy_from_slice(&live.c);len+=1;
   learn(&mut live,&x,1.0,&mut d);}}
 _=>{let mut back=agg(k);let mut front=vec![0.;slot*n];let(mut fh,mut fl)=(0,0);let mut raw:VecDeque<f64>=VecDeque::with_capacity(n*(k+1));let mut br=0;let mut acc=agg(k);
  for _ in 0..rows{for v in x.iter_mut(){*v=r.n();}
   if fl+br==n{if fl==0{acc.w=0.;acc.q=0.;acc.n=0;acc.m.fill(0.);acc.c.fill(0.);raw.make_contiguous();let rs=raw.as_slices().0;for i in (0..br).rev(){let row=&rs[i*(k+1)..][..k+1];learn(&mut acc,&row[1..],row[0],&mut d);let t=&mut front[i*slot..][..slot];t[0]=acc.w;t[1]=acc.q;t[2]=acc.n as f64;t[3..3+k].copy_from_slice(&acc.m);t[3+k..].copy_from_slice(&acc.c);}
      fh=0;fl=br;br=0;raw.clear();back.w=0.;back.q=0.;back.n=0;back.m.fill(0.);back.c.fill(0.);}
     fh+=1;fl-=1;}
   if fl>0{let o=&front[fh*slot..][..slot];let w=o[0]+back.w;let(a,b)=(o[0]/w,back.w/w);out.w=w;out.q=o[1]+back.q;out.n=o[2]as u64+back.n;mix(&mut out,a,&o[3..3+k],&o[3+k..],b,&back.m,&back.c,a*b,&mut d);s+=black_box(&out).c[p-1];}else{s+=black_box(&back).c[p-1];}
   raw.push_back(1.0);raw.extend(x.iter());br+=1;learn(&mut back,&x,1.0,&mut d);}}
 }println!("{s}");}
