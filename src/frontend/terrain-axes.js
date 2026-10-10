import * as THREE from 'three';

// Labels live in plot coordinates and face the camera during rotation.
export class TerrainAxes {
 constructor(scene){this.scene=scene;this.group=new THREE.Group();scene.add(this.group);}
 clear(){for(const child of [...this.group.children]){child.geometry?.dispose();child.material?.map?.dispose();child.material?.dispose();this.group.remove(child);}}
 label(text,x,y,z,width=13){
  const canvas=document.createElement('canvas');const ctx=canvas.getContext('2d');ctx.font='32px Consolas,monospace';
  canvas.width=Math.ceil(ctx.measureText(text).width)+20;canvas.height=48;
  ctx.fillStyle='#202020dd';ctx.fillRect(0,0,canvas.width,48);
  ctx.font='32px Consolas,monospace';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#ddd';ctx.fillText(text,canvas.width/2,24);
  const texture=new THREE.CanvasTexture(canvas);texture.colorSpace=THREE.SRGBColorSpace;
  const material=new THREE.SpriteMaterial({map:texture,depthTest:false,transparent:true});
  const sprite=new THREE.Sprite(material);sprite.position.set(x,y,z);sprite.userData.aspect=canvas.width/48;sprite.scale.set(width,width/sprite.userData.aspect,1);sprite.renderOrder=10;this.group.add(sprite);
 }
 updateLabels(camera,viewportHeight){
  if(!viewportHeight||!this.group.visible)return;
  camera.updateMatrixWorld();
  for(const sprite of this.group.children){
   if(!sprite.isSprite)continue;
   const depth=-sprite.position.clone().applyMatrix4(camera.matrixWorldInverse).z;
   const height=18*2*depth*Math.tan(THREE.MathUtils.degToRad(camera.fov/2))/viewportHeight;
   sprite.scale.set(height*sprite.userData.aspect,height,1);
  }
 }
 line(points){const geometry=new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(...p)));this.group.add(new THREE.Line(geometry,new THREE.LineBasicMaterial({color:0xaaaaaa,depthTest:false})));}
 update(scale,width,depth,height,region){
  this.clear();const x=width/2+8,y=depth/2+8;
  const zx=-width/2-8,zy=-depth/2-8;
  const valueZ=value=>-height+2*height*(value-scale.z_min)/(scale.z_max-scale.z_min);
  const zero=valueZ(0),base=zero>=-height&&zero<=height?zero:-height;
  this.line([[zx,zy,-height],[zx,zy,height]]);
  const labels=[];
  let values=Array.from({length:5},(_,i)=>scale.z_min+(scale.z_max-scale.z_min)*i/4);
  if(scale.z_min<0&&scale.z_max>0){
   values=values.filter((value,index)=>index===0||index===4||Math.abs(value)>(scale.z_max-scale.z_min)*0.08);
   values.push(0);
  }
  for(const value of values.sort((a,b)=>a-b)){
   const z=valueZ(value);
   const text=Number(value.toPrecision(4)).toString();labels.push(text);
   this.line([[zx-1.5,zy,z],[zx+1.5,zy,z]]);this.label(text,zx-7,zy,z,12);
  }
  this.label('Weight (Z)',zx,zy,height+5,19);
  this.group.add(new THREE.ArrowHelper(new THREE.Vector3(1,0,0),new THREE.Vector3(-width/2,y,base),width,0xaaaaaa,3,1.5));
  this.group.add(new THREE.ArrowHelper(new THREE.Vector3(0,1,0),new THREE.Vector3(x,-depth/2,base),depth,0xaaaaaa,3,1.5));
  this.label('Columns',0,y+6,base,18);this.label('Rows',x+8,0,base,14);
  this.label(String(region[2]),-width/2,y,base-3,9);this.label(String(region[3]-1),width/2,y,base-3,9);
  this.label(String(region[0]),x,-depth/2,base-3,9);this.label(String(region[1]-1),x,depth/2,base-3,9);
  return labels;
 }
}
