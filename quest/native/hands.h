// The two controllers, the hands on them, what each button does, and the pointing beam: drawn on the headset itself, so
// they follow at once. Shapes: assets/models.bin (see models.py). The hands are posed by the headset's own hand tracking,
// which knows from the controllers' touch sensors where the fingers are; without it, simple hands are drawn instead.
// Included by navigator.cpp only.
#pragma once
#include <GLES3/gl3.h>
#include <openxr/openxr.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

struct V3 { float x,y,z; };
inline V3 operator+(V3 a,V3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline V3 operator-(V3 a,V3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline V3 operator*(V3 a,float s) { return {a.x*s,a.y*s,a.z*s}; }
inline float dot(V3 a,V3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline V3 cross(V3 a,V3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
inline V3 unit(V3 a) { float n=std::sqrt(dot(a,a)); return n>1e-6f ? a*(1/n) : V3{0,0,1}; }
inline V3 mix(V3 a,V3 b,float t) { return a+(b-a)*t; }

// What one controller feels. pull, squeeze: 0..1.
struct Hand {
    bool tracked=false;
    XrPosef pose{{0,0,0,1},{0,0,0}};
    float pull=0,squeeze=0,stickX=0,stickY=0;
    bool index=false;                                 // index finger on the trigger
    bool stick=false,low=false,high=false,rest=false; // thumb on: stick, A or X, B or Y, the bare plate
    bool lowDown=false,highDown=false,stickDown=false;
    bool jointed=false;                               // the headset knows all joints (wrist first, without the palm)
    XrPosef joints[25];
    bool looked=false;                                // the person looks at it: say what the buttons do
    V3 thumbAt{0,0,0},indexAt{0,0,0},middleAt{0,0,0}; // fingertips of the simple hand; they glide
    bool shown=false;
};

class HandPainter {
    struct Part { XrPosef rest,down; V3 middle; int first,count; };
    struct Model { Part parts[6]; float inverse[25][16]; int first,count; GLuint picture=0; } models[2];
    enum { BODY,TRIGGER,GRIP,STICK,LOW,HIGH };
    GLuint program=0,handProgram=0,tagProgram=0;
    GLuint things=0,hands=0,quad=0,solid=0,plain=0,colour=0,depth=0,tags=0;
    GLint uModel,uView,uColour,uPicture,uGlow,hBones,hView,hGlow,hEye,tView,tAt,tRight,tUp,tCell;
    int ballAt=0,ballCount=0,tubeAt=0,tubeCount=0;
    int width=0,height=0;
    float view[16];
    V3 eyeAt{},eyeRight{},eyeUp{};

public:
    static GLuint link(const char* vertex,const char* fragment) {
        GLuint p=glCreateProgram();
        for(int i=0;i<2;i++) {
            GLuint s=glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
            const char* text=i ? fragment : vertex;
            glShaderSource(s,1,&text,nullptr);
            glCompileShader(s);
            glAttachShader(p,s);
            glDeleteShader(s);
        }
        glLinkProgram(p);
        GLint ok=0;
        glGetProgramiv(p,GL_LINK_STATUS,&ok);
        if(!ok) throw std::runtime_error("Hand shader failed");
        return p;
    }
private:
    static void times(const float* a,const float* b,float* out) {     // column-major 4x4
        for(int c=0;c<4;c++) for(int r=0;r<4;r++) {
            float s=0;
            for(int k=0;k<4;k++) s+=a[k*4+r]*b[c*4+k];
            out[c*4+r]=s;
        }
    }
    static void matrix(const XrPosef& p,float* m) {
        V3 x=turned(p.orientation,{1,0,0}),y=turned(p.orientation,{0,1,0}),z=turned(p.orientation,{0,0,1});
        const float v[16]={x.x,x.y,x.z,0,y.x,y.y,y.z,0,z.x,z.y,z.z,0,p.position.x,p.position.y,p.position.z,1};
        std::copy(v,v+16,m);
    }
    static GLuint buffer(const std::vector<float>& v,int floats,std::initializer_list<int> sizes) {
        GLuint vao,vbo;
        glGenVertexArrays(1,&vao);
        glGenBuffers(1,&vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER,vbo);
        glBufferData(GL_ARRAY_BUFFER,v.size()*4,v.data(),GL_STATIC_DRAW);
        int at=0,i=0;
        for(int n:sizes) {
            glEnableVertexAttribArray(i);
            glVertexAttribPointer(i++,n,GL_FLOAT,GL_FALSE,floats*4,reinterpret_cast<void*>(intptr_t(at*4)));
            at+=n;
        }
        glBindVertexArray(0);
        return vao;
    }
    void draw(int first,int count,const float* model,V3 rgb,GLuint picture=0,V3 glow={0,0,0},float much=0) {
        glUniformMatrix4fv(uModel,1,GL_FALSE,model);
        glUniform3f(uColour,rgb.x,rgb.y,rgb.z);
        glUniform1i(uPicture,picture!=0);
        glUniform4f(uGlow,glow.x,glow.y,glow.z,much);
        if(picture) glBindTexture(GL_TEXTURE_2D,picture);
        glDrawArrays(GL_TRIANGLES,first,count);
    }
    static GLuint upload(int w,int h,const void* rgba,int stride) {
        GLuint t;
        glGenTextures(1,&t);
        glBindTexture(GL_TEXTURE_2D,t);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,stride/4);
        glTexImage2D(GL_TEXTURE_2D,0,GL_SRGB8_ALPHA8,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,rgba);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        return t;
    }

public:
    static constexpr V3 MINT{.10f,.80f,.50f},ORANGE{1.f,.36f,.05f},SKIN{.34f,.40f,.50f};
    int tagMask=0;                                    // which of the ten tags say something
    static constexpr int COLUMNS=2,ROWS=5;            // tags: left trigger, grip, stick, X, Y, then the right hand's

    static V3 turned(XrQuaternionf q,V3 v) {
        V3 u{q.x,q.y,q.z},a=cross(u,v),b=cross(u,a);
        return v+(a*q.w+b)*2;
    }
    static V3 placed(const XrPosef& p,V3 v) {
        return turned(p.orientation,v)+V3{p.position.x,p.position.y,p.position.z};
    }
    // The controller models are made for WebXR's grip, which on the Quest sits elsewhere than OpenXR's: measured on the
    // user's headset (the headset's own fingertips on 4 buttons, 29 times, 2026-12-16), tilted 15 degrees about the
    // controller's x axis and shifted 1.7 cm (y) and 3.3 cm (z). The fingertips were 4.2 cm off before, 0.7-0.8 cm after.
    // The user then fine-tuned it in the headset (settings, controller fit): 0.9 cm less up the handle, 2.4 cm.
    static inline float fitUp=.024f,fitForward=.017f,fitTilt=-.2618f;     // (the person may fine-tune them: Navigator.java)
    static XrPosef controller(const XrPosef& grip) {
        const float tilt=fitTilt;
        const XrQuaternionf q{std::sin(tilt/2),0,0,std::cos(tilt/2)},g=grip.orientation;
        XrPosef out;
        out.orientation={g.w*q.x+g.x*q.w+g.y*q.z-g.z*q.y, g.w*q.y-g.x*q.z+g.y*q.w+g.z*q.x,
                         g.w*q.z+g.x*q.y-g.y*q.x+g.z*q.w, g.w*q.w-g.x*q.x-g.y*q.y-g.z*q.z};
        V3 at=placed(grip,{0,-fitForward,-fitUp});
        out.position={at.x,at.y,at.z};
        return out;
    }

    void init(const uint8_t* bytes,size_t size) {
        program=link(
            "#version 300 es\nlayout(location=0) in vec3 at;layout(location=1) in vec3 normal;layout(location=2) in vec2 uv;"
            "uniform mat4 model,view;out vec3 n;out vec2 t;"
            "void main(){n=mat3(model)*normal;t=uv;gl_Position=view*(model*vec4(at,1.));}",
            "#version 300 es\nprecision highp float;in vec3 n;in vec2 t;uniform vec3 colour;uniform bool pictured;"
            "uniform vec4 glow;uniform sampler2D picture;out vec4 o;"
            "void main(){vec3 m=normalize(n);vec3 c=pictured?texture(picture,t).rgb*1.15+.010:colour;c=mix(c,glow.rgb,glow.a);"
            "float l=.40+.50*max(0.,dot(m,normalize(vec3(.3,1.,.4))))+.14*max(0.,dot(m,normalize(vec3(-.6,.2,-.5))));"
            "o=vec4(c*l,1.);}");
        uModel=glGetUniformLocation(program,"model");
        uView=glGetUniformLocation(program,"view");
        uColour=glGetUniformLocation(program,"colour");
        uPicture=glGetUniformLocation(program,"pictured");
        uGlow=glGetUniformLocation(program,"glow");
        handProgram=link(
            "#version 300 es\nlayout(location=0) in vec3 at;layout(location=1) in vec3 normal;"
            "layout(location=2) in vec4 joint;layout(location=3) in vec4 weight;"
            "uniform mat4 bones[25],view;uniform vec4 glow[25];out vec3 n,w;out vec4 g;"
            "void main(){mat4 b=mat4(0.);g=vec4(0.);for(int i=0;i<4;i++){int k=int(joint[i]+.5);b+=weight[i]*bones[k];"
            "g+=weight[i]*vec4(glow[k].rgb*glow[k].a,glow[k].a);}"
            "vec4 p=b*vec4(at,1.);w=p.xyz;n=mat3(b)*normal;gl_Position=view*p;}",
            "#version 300 es\nprecision highp float;in vec3 n,w;in vec4 g;uniform vec3 eye;out vec4 o;"
            "void main(){vec3 m=normalize(n),v=normalize(eye-w);vec3 c=mix(vec3(.34,.40,.50),g.rgb/max(g.a,.001),clamp(g.a,0.,1.));"
            "float l=.34+.52*max(0.,dot(m,normalize(vec3(.3,1.,.4))))+.14*max(0.,dot(m,normalize(vec3(-.6,.2,-.5))));"
            "float rim=pow(1.-max(0.,dot(m,v)),3.);o=vec4(c*l+vec3(.16,.20,.26)*rim,1.);}");
        hBones=glGetUniformLocation(handProgram,"bones");
        hView=glGetUniformLocation(handProgram,"view");
        hGlow=glGetUniformLocation(handProgram,"glow");
        hEye=glGetUniformLocation(handProgram,"eye");
        tagProgram=link(
            "#version 300 es\nlayout(location=0) in vec2 at;uniform mat4 view;uniform vec3 place,right,up;uniform vec4 cell;out vec2 t;"
            "void main(){t=cell.xy+vec2(at.x+.5,.5-at.y)*cell.zw;gl_Position=view*vec4(place+right*at.x+up*at.y,1.);}",
            "#version 300 es\nprecision highp float;in vec2 t;uniform sampler2D picture;out vec4 o;void main(){o=texture(picture,t);}");
        tView=glGetUniformLocation(tagProgram,"view");
        tAt=glGetUniformLocation(tagProgram,"place");
        tRight=glGetUniformLocation(tagProgram,"right");
        tUp=glGetUniformLocation(tagProgram,"up");
        tCell=glGetUniformLocation(tagProgram,"cell");

        std::vector<float> v,h;
        size_t at=0;
        auto take=[&](void* to,size_t n) {
            if(at+n>size) throw std::runtime_error("models.bin is damaged");
            memcpy(to,bytes+at,n);
            at+=n;
        };
        auto corners=[&](std::vector<float>& to,int floats,int& first,int& count) {
            int32_t n;
            take(&n,4);
            if(n<0 || n>200000) throw std::runtime_error("models.bin is damaged");
            first=to.size()/floats;
            count=n;
            to.resize(to.size()+size_t(n)*floats);
            take(to.data()+size_t(first)*floats,size_t(n)*floats*4);
        };
        for(Model& m:models) {
            for(Part& p:m.parts) {
                float q[17];
                take(q,sizeof q);
                p.rest={{q[3],q[4],q[5],q[6]},{q[0],q[1],q[2]}};
                p.down={{q[10],q[11],q[12],q[13]},{q[7],q[8],q[9]}};
                p.middle={q[14],q[15],q[16]};
                corners(v,8,p.first,p.count);
            }
            take(m.inverse,sizeof m.inverse);
            corners(h,14,m.first,m.count);
        }
        hands=buffer(h,14,{3,3,4,4});
        constexpr int N=20,M=12;
        constexpr float pi=3.14159265f;
        auto add=[&](V3 p,V3 n) { v.insert(v.end(),{p.x,p.y,p.z,n.x,n.y,n.z,0,0}); };
        auto ball=[&](int i,int j) {
            float a=2*pi*i/N,b=pi*j/M-pi/2;
            V3 p{std::cos(a)*std::cos(b),std::sin(a)*std::cos(b),std::sin(b)};
            add(p,p);
        };
        ballAt=v.size()/8;
        for(int i=0;i<N;i++) for(int j=0;j<M;j++) {
            ball(i,j); ball(i+1,j); ball(i+1,j+1);
            ball(i,j); ball(i+1,j+1); ball(i,j+1);
        }
        ballCount=v.size()/8-ballAt;
        tubeAt=ballAt+ballCount;                      // radius 1, from z=0 to z=1
        for(int i=0;i<N;i++) {
            float a=2*pi*i/N,b=2*pi*(i+1)/N;
            V3 p{std::cos(a),std::sin(a),0},q{std::cos(b),std::sin(b),0},up{0,0,1};
            add(p,p); add(q,q); add(q+up,q); add(p,p); add(q+up,q); add(p+up,p);
        }
        tubeCount=v.size()/8-tubeAt;
        things=buffer(v,8,{3,3,2});
        quad=buffer({-.5f,-.5f,.5f,-.5f,.5f,.5f,-.5f,-.5f,.5f,.5f,-.5f,.5f},2,{2});
        glGenFramebuffers(1,&solid);
        glGenFramebuffers(1,&plain);
        if(glGetError()!=GL_NO_ERROR) throw std::runtime_error("Loading the hands failed");
    }
    void picture(bool right,int w,int h,const void* rgba,int stride) { models[right].picture=upload(w,h,rgba,stride); }
    void tagPicture(int w,int h,const void* rgba,int stride) {
        if(tags) glDeleteTextures(1,&tags);
        tags=upload(w,h,rgba,stride);
    }

    void size(int w,int h,GLenum format) {
        if(w==width && h==height) return;
        width=w; height=h;
        if(colour) { glDeleteRenderbuffers(1,&colour); glDeleteRenderbuffers(1,&depth); }
        glGenRenderbuffers(1,&colour);
        glGenRenderbuffers(1,&depth);
        glBindRenderbuffer(GL_RENDERBUFFER,colour);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER,4,format,w,h);
        glBindRenderbuffer(GL_RENDERBUFFER,depth);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER,4,GL_DEPTH_COMPONENT24,w,h);
        glBindFramebuffer(GL_FRAMEBUFFER,solid);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_RENDERBUFFER,colour);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) throw std::runtime_error("Hand framebuffer failed");
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }

    void begin(const XrView& eye) {
        glBindFramebuffer(GL_FRAMEBUFFER,solid);
        glViewport(0,0,width,height);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glDisable(GL_SCISSOR_TEST);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glClearColor(0,0,0,0);
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        float l=std::tan(eye.fov.angleLeft),r=std::tan(eye.fov.angleRight),
              d=std::tan(eye.fov.angleDown),u=std::tan(eye.fov.angleUp),n=.02f,f=20.f;
        const float lens[16]={2/(r-l),0,0,0, 0,2/(u-d),0,0, (r+l)/(r-l),(u+d)/(u-d),-(f+n)/(f-n),-1, 0,0,-2*f*n/(f-n),0};
        auto q=eye.pose.orientation;
        auto p=eye.pose.position;
        V3 x=turned(q,{1,0,0}),y=turned(q,{0,1,0}),z=turned(q,{0,0,1});
        eyeAt={p.x,p.y,p.z}; eyeRight=x; eyeUp=y;
        const float from[16]={x.x,y.x,z.x,0, x.y,y.y,z.y,0, x.z,y.z,z.z,0, -dot(x,eyeAt),-dot(y,eyeAt),-dot(z,eyeAt),1};
        times(lens,from,view);
        glActiveTexture(GL_TEXTURE0);
        useThings();
    }
    void useThings() {
        glUseProgram(program);
        glBindVertexArray(things);
        glUniformMatrix4fv(uView,1,GL_FALSE,view);
    }

    void end(GLuint texture) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER,solid);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER,plain);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
        glBlitFramebuffer(0,0,width,height,0,0,width,height,GL_COLOR_BUFFER_BIT,GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glBindVertexArray(0);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        if(glGetError()!=GL_NO_ERROR) throw std::runtime_error("Drawing the hands failed");
    }

    void ball(V3 at,float r,V3 rgb) {
        const float m[16]={r,0,0,0,0,r,0,0,0,0,r,0,at.x,at.y,at.z,1};
        draw(ballAt,ballCount,m,rgb);
    }
    void tube(V3 a,V3 b,float r,V3 rgb) {
        V3 z=b-a,w=unit(z),x=unit(std::fabs(w.y)<.9f ? cross(w,{0,1,0}) : cross(w,{1,0,0}))*r,y=cross(w,x);
        const float m[16]={x.x,x.y,x.z,0,y.x,y.y,y.z,0,z.x,z.y,z.z,0,a.x,a.y,a.z,1};
        draw(tubeAt,tubeCount,m,rgb);
    }

    // Mint: a finger rests there. Orange: pressed.
    void hand(Hand& h,bool right) {
        if(!h.tracked) { h.shown=false; return; }
        Model& m=models[right];
        float at[16],mine[16],all[16];
        const XrPosef body=controller(h.pose);
        matrix(body,at);
        const float much[6]={0,h.pull,h.squeeze,h.stickDown ? 1.f : 0.f,h.lowDown ? 1.f : 0.f,h.highDown ? 1.f : 0.f};
        const bool on[6]={false,h.index || h.pull>.02f,h.squeeze>.05f,h.stick,h.low,h.high};
        for(int i=0;i<6;i++) {
            const Part& p=m.parts[i];
            XrPosef q=p.rest;
            auto& a=q.orientation;
            auto b=p.down.orientation;
            float t=much[i];
            a={a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t,a.z+(b.z-a.z)*t,a.w+(b.w-a.w)*t};
            float n=1/std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w);
            a={a.x*n,a.y*n,a.z*n,a.w*n};
            auto& c=q.position;
            auto d=p.down.position;
            c={c.x+(d.x-c.x)*t,c.y+(d.y-c.y)*t,c.z+(d.z-c.z)*t};
            matrix(q,mine);
            if(i==STICK) {                            // it leans up to ten degrees
                float x=std::sin(.0873f*h.stickY*-1),z=std::sin(.0873f*h.stickX*-1),lean[16],both[16];
                float w=std::sqrt(std::max(0.f,1-x*x-z*z));
                matrix({{x,0,z,w},{0,0,0}},lean);
                times(mine,lean,both);
                std::copy(both,both+16,mine);
            }
            times(at,mine,all);
            bool down=t>.6f;
            draw(p.first,p.count,all,{.5f,.5f,.5f},m.picture,down ? ORANGE : MINT,down ? .75f : on[i] ? .45f : 0.f);
        }
        if(h.jointed) skinned(h,m);
        else simple(h,m,right,body);
    }

    void skinned(const Hand& h,const Model& m) {
        float bones[25*16],glow[25*4]{},at[16];
        for(int i=0;i<25;i++) {
            matrix(h.joints[i],at);
            times(at,m.inverse[i],bones+16*i);
        }
        auto light=[&](int joint,bool down) {
            V3 c=down ? ORANGE : MINT;
            const float g[4]={c.x,c.y,c.z,.8f};
            std::copy(g,g+4,glow+4*joint);
        };
        bool thumbDown=h.stickDown||h.lowDown||h.highDown;
        if(h.stick||h.low||h.high||h.rest||thumbDown) light(4,thumbDown);
        if(h.index || h.pull>.02f) light(9,h.pull>.6f);
        if(h.squeeze>.05f) light(14,h.squeeze>.6f);
        glUseProgram(handProgram);
        glBindVertexArray(hands);
        glUniformMatrix4fv(hView,1,GL_FALSE,view);
        glUniformMatrix4fv(hBones,25,GL_FALSE,bones);
        glUniform4fv(hGlow,25,glow);
        glUniform3f(hEye,eyeAt.x,eyeAt.y,eyeAt.z);
        glDrawArrays(GL_TRIANGLES,m.first,m.count);
        useThings();
    }

    void finger(V3 a,V3 b,V3 c,float r,V3 tip) {
        tube(a,b,r,SKIN); tube(b,c,r*.92f,SKIN);
        ball(a,r,SKIN); ball(b,r,SKIN); ball(c,r*.95f,tip);
    }
    void simple(Hand& h,const Model& m,bool right,const XrPosef& body) {
        // OpenXR's grip pose: x to the right, -z along the handle towards the thumb, y back towards the person.
        float side=right ? 1 : -1;
        auto p=[&](V3 q) { return placed(body,{q.x*side,-q.z,-q.y}); };             // (outwards, up the handle, forward)
        auto over=[&](int part) {                     // the thumb on top of a button
            V3 q=m.parts[part].middle;
            return V3{q.x*side,-q.z+.008f,-q.y-.011f};
        };
        bool thumbOn=h.stick||h.low||h.high||h.rest||h.stickDown||h.lowDown||h.highDown,onTrigger=h.index || h.pull>.02f;
        V3 thumb=h.stick||h.stickDown ? over(STICK) : h.high||h.highDown ? over(HIGH) : h.low||h.lowDown ? over(LOW)
               : h.rest ? V3{-.018f,.030f,-.022f} : V3{.020f,.070f,-.030f};
        V3 index=onTrigger ? V3{-.006f,.026f,.042f-.008f*h.pull} : V3{.018f,.040f,.085f};
        V3 middle=h.squeeze>.02f ? V3{-.014f,-.004f,.026f} : V3{-.004f,-.002f,.042f};
        float glide=h.shown ? .35f : 1.f;
        h.thumbAt=mix(h.thumbAt,thumb,glide);
        h.indexAt=mix(h.indexAt,index,glide);
        h.middleAt=mix(h.middleAt,middle,glide);
        h.shown=true;
        tube(p({.033f,-.045f,-.004f}),p({.033f,.012f,-.004f}),.0150f,SKIN);
        ball(p({.033f,-.045f,-.004f}),.0150f,SKIN); ball(p({.033f,.012f,-.004f}),.0150f,SKIN);
        tube(p({.034f,-.030f,-.012f}),p({.040f,-.062f,-.046f}),.0165f,SKIN);
        ball(p({.040f,-.062f,-.046f}),.0165f,SKIN);
        V3 bend=mix({.034f,.010f,-.020f},h.thumbAt,.55f);
        bend.z-=.012f;
        finger(p({.034f,.004f,-.018f}),p(bend),p(h.thumbAt),.0088f,thumbOn ? MINT : SKIN);
        V3 knuckle=mix({.034f,.014f,.012f},h.indexAt,.55f);
        knuckle.x+=onTrigger ? .010f : .001f;
        finger(p({.034f,.014f,.010f}),p(knuckle),p(h.indexAt),.0080f,onTrigger ? MINT : SKIN);
        finger(p({.034f,-.004f,.010f}),p({.024f,-.004f,.036f}),p(h.middleAt),.0082f,h.squeeze>.02f ? MINT : SKIN);
        finger(p({.034f,-.022f,.008f}),p({.023f,-.023f,.031f}),p({-.011f,-.023f,.020f}),.0078f,SKIN);
        finger(p({.033f,-.040f,.004f}),p({.021f,-.041f,.024f}),p({-.010f,-.041f,.012f}),.0068f,SKIN);
    }

    void beam(V3 from,V3 way,float length,bool good) {
        V3 rgb=good ? V3{.10f,.95f,.50f} : V3{.45f,.50f,.58f};
        tube(from+way*.03f,from+way*std::max(.05f,length),.0016f,rgb);
        ball(from+way*length,.007f,rgb);
    }

    // Beside each button a small sign that says what it does, while the person looks at the controller. After the hands.
    void signs(const Hand& h,bool right) {
        if(!h.tracked || !h.looked || !tags) return;
        const int part[5]={TRIGGER,GRIP,STICK,LOW,HIGH};
        // One above the other, on the side away from the other hand: they must not cover each other's.
        const XrPosef body=controller(h.pose);
        V3 c=placed(body,models[right].parts[BODY].middle),out=eyeRight*(right ? 1.f : -1.f);
        V3 spot[5];
        const float up[5]={.012f,-.012f,.036f,.060f,.084f};
        float big=std::min(1.6f,std::max(1.f,std::sqrt(dot(c-eyeAt,c-eyeAt))/.42f));            // readable at arm's length
        for(int i=0;i<5;i++) spot[i]=c+out*(.125f*big)+eyeUp*(up[i]*big);
        for(int i=0;i<5;i++) {
            if(!(tagMask>>(i+(right ? 5 : 0)) & 1)) continue;
            V3 knob=placed(body,models[right].parts[part[i]].middle);
            tube(knob,spot[i]-out*(.039f*big),.0006f,{.75f,.80f,.85f});
        }
        glUseProgram(tagProgram);
        glBindVertexArray(quad);
        glBindTexture(GL_TEXTURE_2D,tags);
        glUniformMatrix4fv(tView,1,GL_FALSE,view);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE,GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_DEPTH_TEST);
        for(int i=0;i<5;i++) {
            int k=i+(right ? 5 : 0);
            if(!(tagMask>>k & 1)) continue;
            V3 x=eyeRight*(.080f*big),y=eyeUp*(.015f*big);
            glUniform3f(tAt,spot[i].x,spot[i].y,spot[i].z);
            glUniform3f(tRight,x.x,x.y,x.z);
            glUniform3f(tUp,y.x,y.y,y.z);
            glUniform4f(tCell,float(k/ROWS)/COLUMNS,float(k%ROWS)/ROWS,1.f/COLUMNS,1.f/ROWS);
            glDrawArrays(GL_TRIANGLES,0,6);
        }
        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);
        useThings();
    }
};
