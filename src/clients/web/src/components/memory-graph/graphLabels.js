// Use viewport pixels for labels. The graph can zoom out to hundreds of nodes
// while the names of hubs and selected entities remain legible.
export function placeLabels(nodes, width, height) {
  const obstacles = nodes.map(({x,y,r})=>[x-r,y-r,x+r,y+r])
  const result = new Map()
  const ordered = nodes.slice().sort((a,b)=>b.rank-a.rank)
  for(const {id,x,y,r,w,h,hidden} of ordered) {
    if(hidden || x<0 || y<0 || x>width || y>height) continue
    const candidates = [
      [x-w/2,y+r+4], [x-w/2,y-r-4-h],
      [x+r+5,y-h/2], [x-r-5-w,y-h/2]
    ]
    for(const [left,top] of candidates) {
      if(left<2 || top<2 || left+w>width-2 || top+h>height-2) continue
      if(obstacles.some(([l,t,right,bottom])=>left<right+1 && left+w>l-1 && top<bottom+1 && top+h>t-1)) continue
      obstacles.push([left,top,left+w,top+h])
      result.set(id,[Math.round(left),Math.round(top)])
      break
    }
  }
  return result
}
