function predict([words,temp], weights, text){
  const tokens=text.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g)?.slice(-10)||[]
  const ids=tokens.map(t=>Math.max(1,words.indexOf(t)))
  if(!ids.some(i=>i>1))return []
  let offset=words.length*48
  function take(n){offset+=n;return weights.subarray(offset-n,offset)}
  const W=take(48*256),R=take(64*256),b=take(256)
  const h=new Float32Array(64),c=h.slice()
  function add(out,x,w){
    for(let i=0;i<x.length;i++)
      for(let j=0;j<out.length;j++)out[j]+=x[i]*w[i*out.length+j]
  }
  const sigmoid=x=>1/(1+Math.exp(-x))
  for(const id of ids){
    const z=b.slice()
    add(z,weights.subarray(id*48,id*48+48),W)
    add(z,h,R)
    for(let j=0;j<64;j++){
      c[j]=sigmoid(z[j+64])*c[j]+sigmoid(z[j])*Math.tanh(z[j+128])
      h[j]=sigmoid(z[j+192])*Math.tanh(c[j])
    }
  }
  const dense=take(64*words.length), scores=take(words.length).slice()
  add(scores,h,dense)
  const probs=scores.map((s,i)=>i<2?0:Math.exp(s/temp))
  const sum=probs.reduce((a,b)=>a+b)
  return words.map((w,i)=>[w,probs[i]/sum]).sort((a,b)=>b[1]-a[1]).slice(0,5)
}
