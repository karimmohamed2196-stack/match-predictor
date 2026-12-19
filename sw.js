var V="mp-v4",SHELL=["./","manifest.webmanifest","icon-192.png","icon-512.png"];
function offline(){return new Response("",{status:503,statusText:"offline"})}
function timeout(p,ms){return new Promise(function(res,rej){var t=setTimeout(function(){rej(new Error("timeout"))},ms);p.then(function(x){clearTimeout(t);res(x)},function(e){clearTimeout(t);rej(e)})})}
self.addEventListener("install",function(e){e.waitUntil(caches.open(V).then(function(c){return Promise.all(SHELL.map(function(u){return c.add(u).catch(function(){})}))}).then(function(){return self.skipWaiting()}))});
// activating v4 also deletes every older cache (removes the per-request data.json copies)
self.addEventListener("activate",function(e){e.waitUntil(caches.keys().then(function(K){return Promise.all(K.filter(function(k){return k!==V}).map(function(k){return caches.delete(k)}))}).then(function(){return self.clients.claim()}))});
self.addEventListener("fetch",function(e){
 var r=e.request;if(r.method!=="GET")return;var u=new URL(r.url);
 if(u.hostname==="fonts.googleapis.com"||u.hostname==="fonts.gstatic.com"){
  e.respondWith(caches.open(V).then(function(c){return c.match(r).then(function(m){var f=fetch(r).then(function(x){if(x&&(x.ok||x.type==="opaque"))c.put(r,x.clone());return x}).catch(function(){return m||offline()});return m||f})}));return}
 if(u.origin!==location.origin)return;
 var isData=/data\.json$/.test(u.pathname),isNav=r.mode==="navigate";
 if(isData){
  // one cache entry for data.json (the ?t= query is ignored); network first, 10s limit, then the saved copy
  var K=u.origin+u.pathname;
  var net=fetch(r,{cache:"no-store"}).then(function(x){if(x.ok){var y=x.clone();caches.open(V).then(function(c){return c.put(K,y)}).catch(function(){})}return x});
  e.respondWith(timeout(net,10000).catch(function(){return caches.match(K).then(function(m){return m||offline()})}));return}
 if(isNav){
  var nn=fetch(r,{cache:"no-store"}).then(function(x){if(x.ok){var y=x.clone();caches.open(V).then(function(c){return c.put("./",y)}).catch(function(){})}return x});
  e.respondWith(timeout(nn,4000).catch(function(){return caches.match("./").then(function(m){return m||offline()})}));return}
 e.respondWith(caches.match(r).then(function(m){return m||fetch(r).catch(offline)}));
});
self.addEventListener("notificationclick",function(e){e.notification.close();
 e.waitUntil(self.clients.matchAll({type:"window",includeUncontrolled:true}).then(function(L){for(var i=0;i<L.length;i++){if("focus" in L[i])return L[i].focus()}return self.clients.openWindow("./")}))});
