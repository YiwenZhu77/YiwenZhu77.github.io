// Lazy, local-only syntax data shared by the compact panel and full-file view.
(()=>{
 let index;const cache=new Map();
 async function load(file){
  if(cache.has(file))return cache.get(file);
  const pending=(async()=>{
   index ||= fetch('syntax-index.json').then(r=>{if(!r.ok)throw Error('语法索引读取失败');return r.json();});
   const manifest=await index,url=manifest.files[file];if(!url)throw Error('未收录该源码文件');
   const response=await fetch(url);if(!response.ok)throw Error('源码高亮数据读取失败');return response.json();
  })();cache.set(file,pending);return pending;
 }
 window.codeSyntax={load};
})();
