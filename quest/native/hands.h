// The two controllers and the fingers on them, drawn on the headset itself, so they follow the hands at once.
// The controllers feel where thumb and index finger rest and how far trigger and grip are pulled; the other fingers
// just hold on. Also the pointing beam. Included by navigator.cpp only.
#pragma once
#include <GLES3/gl3.h>
#include <openxr/openxr.h>
#include <algorithm>
#include <cmath>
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
    V3 thumbAt{0,0,0},indexAt{0,0,0},middleAt{0,0,0}; // fingertips as drawn; they glide
    bool shown=false;
};

class HandPainter {
    struct Vertex { V3 at,normal; };
    GLuint program=0,vao=0,buffer=0,solid[2]{},plain[2]{};  // (framebuffers: with and without smoothing)
    GLuint colour=0,depth=0;
    GLint uModel,uView,uColour,uNormal;
    int ballAt=0,ballCount=0,tubeAt=0,tubeCount=0;
    int width=0,height=0;
    float view[16];

    static GLuint shader(GLenum kind,const char* text) {
        GLuint s=glCreateShader(kind);
        glShaderSource(s,1,&text,nullptr);
        glCompileShader(s);
        GLint ok=0;
        glGetShaderiv(s,GL_COMPILE_STATUS,&ok);
        if(!ok) throw std::runtime_error("Hand shader failed");
        return s;
    }
    static void times(const float* a,const float* b,float* out) {     // column-major 4x4
        for(int c=0;c<4;c++) for(int r=0;r<4;r++) {
            float s=0;
            for(int k=0;k<4;k++) s+=a[k*4+r]*b[c*4+k];
            out[c*4+r]=s;
        }
    }
    void shape(int first,int count,V3 x,V3 y,V3 z,V3 at,V3 rgb) {
        const float model[16]={x.x,x.y,x.z,0,y.x,y.y,y.z,0,z.x,z.y,z.z,0,at.x,at.y,at.z,1};
        auto inv=[](V3 a) { return a*(1/std::max(dot(a,a),1e-12f)); };  // (axes stay at right angles)
        V3 nx=inv(x),ny=inv(y),nz=inv(z);
        const float normal[9]={nx.x,nx.y,nx.z,ny.x,ny.y,ny.z,nz.x,nz.y,nz.z};
        glUniformMatrix4fv(uModel,1,GL_FALSE,model);
        glUniformMatrix3fv(uNormal,1,GL_FALSE,normal);
        glUniform3f(uColour,rgb.x,rgb.y,rgb.z);
        glDrawArrays(GL_TRIANGLES,first,count);
    }

public:
    // Where things are on a controller: right, up (along the handle to the thumb), forward. side: +1 right hand.
    struct Place {
        V3 r,u,f,at;
        float side;
        V3 operator()(float a,float b,float c) const { return at+r*(a*side)+u*b+f*c; }
        V3 operator()(V3 p) const { return (*this)(p.x,p.y,p.z); }
    };

    void init() {
        program=glCreateProgram();
        glAttachShader(program,shader(GL_VERTEX_SHADER,
            "#version 300 es\nlayout(location=0) in vec3 at;layout(location=1) in vec3 normal;"
            "uniform mat4 model,view;uniform mat3 turn;out vec3 n;"
            "void main(){n=turn*normal;gl_Position=view*(model*vec4(at,1.));}"));
        glAttachShader(program,shader(GL_FRAGMENT_SHADER,
            "#version 300 es\nprecision mediump float;in vec3 n;uniform vec3 colour;out vec4 o;"
            "void main(){vec3 m=normalize(n);float l=.42+.48*max(0.,dot(m,normalize(vec3(.3,1.,.4))))"
            "+.10*max(0.,dot(m,normalize(vec3(-.6,.2,-.5))));o=vec4(colour*l,1.);}"));
        glLinkProgram(program);
        GLint ok=0;
        glGetProgramiv(program,GL_LINK_STATUS,&ok);
        if(!ok) throw std::runtime_error("Hand shader failed");
        uModel=glGetUniformLocation(program,"model");
        uView=glGetUniformLocation(program,"view");
        uColour=glGetUniformLocation(program,"colour");
        uNormal=glGetUniformLocation(program,"turn");
        std::vector<Vertex> v;
        constexpr int N=20,M=12;
        constexpr float pi=3.14159265f;
        auto ball=[&](int i,int j) {
            float a=2*pi*i/N,b=pi*j/M-pi/2;
            V3 p{std::cos(a)*std::cos(b),std::sin(a)*std::cos(b),std::sin(b)};
            v.push_back({p,p});
        };
        for(int i=0;i<N;i++) for(int j=0;j<M;j++) {
            ball(i,j); ball(i+1,j); ball(i+1,j+1);
            ball(i,j); ball(i+1,j+1); ball(i,j+1);
        }
        ballCount=v.size();
        tubeAt=ballCount;                             // radius 1, from z=0 to z=1, with lids
        for(int i=0;i<N;i++) {
            float a=2*pi*i/N,b=2*pi*(i+1)/N;
            V3 p{std::cos(a),std::sin(a),0},q{std::cos(b),std::sin(b),0},up{0,0,1},down{0,0,-1};
            v.insert(v.end(),{{p,p},{q,q},{q+up,q},{p,p},{q+up,q},{p+up,p}});
            v.insert(v.end(),{{up,up},{p+up,up},{q+up,up},{V3{0,0,0},down},{q,down},{p,down}});
        }
        tubeCount=v.size()-tubeAt;
        glGenVertexArrays(1,&vao);
        glGenBuffers(1,&buffer);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER,buffer);
        glBufferData(GL_ARRAY_BUFFER,v.size()*sizeof(Vertex),v.data(),GL_STATIC_DRAW);
        for(int i=0;i<2;i++) {
            glEnableVertexAttribArray(i);
            glVertexAttribPointer(i,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<void*>(i*sizeof(V3)));
        }
        glBindVertexArray(0);
        glGenFramebuffers(1,solid);
        glGenFramebuffers(1,plain);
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
        glBindFramebuffer(GL_FRAMEBUFFER,solid[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_RENDERBUFFER,colour);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) throw std::runtime_error("Hand framebuffer failed");
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }

    void begin(const XrView& eye) {
        glBindFramebuffer(GL_FRAMEBUFFER,solid[0]);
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
        V3 x=turned(q,{1,0,0}),y=turned(q,{0,1,0}),z=turned(q,{0,0,1}),e{p.x,p.y,p.z};
        const float from[16]={x.x,y.x,z.x,0, x.y,y.y,z.y,0, x.z,y.z,z.z,0, -dot(x,e),-dot(y,e),-dot(z,e),1};
        times(lens,from,view);
        glUseProgram(program);
        glBindVertexArray(vao);
        glUniformMatrix4fv(uView,1,GL_FALSE,view);
    }

    void end(GLuint texture) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER,solid[0]);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER,plain[0]);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
        glBlitFramebuffer(0,0,width,height,0,0,width,height,GL_COLOR_BUFFER_BIT,GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glBindVertexArray(0);
        glDisable(GL_DEPTH_TEST);
        if(glGetError()!=GL_NO_ERROR) throw std::runtime_error("Drawing the hands failed");
    }

    static V3 turned(XrQuaternionf q,V3 v) {
        V3 u{q.x,q.y,q.z},a=cross(u,v),b=cross(u,a);
        return v+(a*q.w+b)*2;
    }
    void ball(V3 at,float r,V3 rgb) { shape(ballAt,ballCount,{r,0,0},{0,r,0},{0,0,r},at,rgb); }
    void egg(const Place& p,V3 at,V3 r,V3 rgb) { shape(ballAt,ballCount,p.r*r.x,p.u*r.y,p.f*r.z,p(at),rgb); }
    void tube(V3 a,V3 b,float r,V3 rgb) {
        V3 z=b-a,w=unit(z),x=unit(std::fabs(w.y)<.9f ? cross(w,{0,1,0}) : cross(w,{1,0,0})),y=cross(w,x);
        shape(tubeAt,tubeCount,x*r,y*r,z,a,rgb);
    }
    void finger(V3 a,V3 b,V3 c,float r,V3 skin,V3 tip) {
        tube(a,b,r,skin); tube(b,c,r*.92f,skin);
        ball(a,r,skin); ball(b,r,skin); ball(c,r*.95f,tip);
    }

    // Colours are linear light. Mint: a finger rests there. Orange: pressed.
    void hand(Hand& h,bool right) {
        if(!h.tracked) { h.shown=false; return; }
        const V3 shell{.55f,.57f,.60f},dark{.06f,.07f,.09f},skin{.30f,.42f,.58f},mint{.10f,.80f,.50f},orange{1.f,.36f,.05f};
        auto q=h.pose.orientation;
        auto o=h.pose.position;
        // OpenXR's grip pose: x to the right, -z along the handle towards the thumb, y back towards the person.
        Place p{turned(q,{1,0,0}),turned(q,{0,0,-1}),turned(q,{0,-1,0}),{o.x,o.y,o.z},right ? 1.f : -1.f};
        // the controller
        tube(p(0,-.052f,-.010f),p(0,.022f,.004f),.0155f,shell);
        ball(p(0,-.052f,-.010f),.0155f,shell);
        egg(p,{0,.034f,.014f},{.025f,.013f,.031f},shell);
        const V3 stick{-.009f,.047f,.026f},low{.009f,.047f,.006f},high{.013f,.047f,.023f},plate{-.012f,.047f,.003f};
        auto knob=[&](V3 at,float r,bool touched,bool pressed,float up) {
            tube(p(at.x,at.y-.004f,at.z),p(at.x,at.y+up-(pressed ? .002f : 0),at.z),r,pressed ? orange : touched ? mint : dark);
        };
        V3 top{stick.x+h.stickX*.005f*p.side,stick.y+.010f,stick.z+h.stickY*.005f};
        tube(p(stick),p(top),.0035f,dark);
        tube(p(top.x,top.y-.002f,top.z),p(top.x,top.y+.002f,top.z),.0078f,h.stickDown ? orange : h.stick ? mint : dark);
        knob(low,.0048f,h.low,h.lowDown,.003f);
        knob(high,.0048f,h.high,h.highDown,.003f);
        V3 pulled=h.pull>.6f ? orange : h.index ? mint : dark;
        egg(p,{0,.020f,.040f-.010f*h.pull},{.0085f,.011f,.009f},pulled);
        egg(p,{-.002f,-.008f,.017f-.004f*h.squeeze},{.007f,.014f,.007f},h.squeeze>.5f ? orange : h.squeeze>.05f ? mint : dark);
        // the fingers
        V3 thumb=h.stick||h.stickDown ? V3{top.x,top.y+.009f,top.z} : h.high||h.highDown ? V3{high.x,high.y+.010f,high.z}
               : h.low||h.lowDown ? V3{low.x,low.y+.010f,low.z} : h.rest ? V3{plate.x,plate.y+.009f,plate.z}
               : V3{.018f,.084f,.004f};
        bool onTrigger=h.index || h.pull>.02f;
        V3 index=onTrigger ? V3{-.002f,.021f,.056f-.010f*h.pull} : V3{.016f,.030f,.098f};
        V3 middle=h.squeeze>.02f ? V3{-.012f,-.004f,.032f-.004f*h.squeeze} : V3{-.004f,-.002f,.046f};
        float glide=h.shown ? .35f : 1.f;
        h.thumbAt=mix(h.thumbAt,thumb,glide);
        h.indexAt=mix(h.indexAt,index,glide);
        h.middleAt=mix(h.middleAt,middle,glide);
        h.shown=true;
        egg(p,{.033f,-.012f,-.002f},{.0125f,.040f,.025f},skin);                // the palm
        tube(p(.034f,-.030f,-.012f),p(.040f,-.062f,-.046f),.0165f,skin);       // the wrist
        ball(p(.040f,-.062f,-.046f),.0165f,skin);
        ball(p(.030f,.010f,-.015f),.0125f,skin);                               // the ball of the thumb
        bool thumbOn=h.stick||h.low||h.high||h.rest||h.stickDown||h.lowDown||h.highDown;
        V3 bend=mix({.030f,.030f,-.014f},h.thumbAt,.52f);
        bend.y+=thumbOn ? .012f : .002f;
        finger(p(.031f,.016f,-.016f),p(bend),p(h.thumbAt),.0088f,skin,thumbOn ? mint : skin);
        V3 knuckle=mix({.033f,.018f,.016f},h.indexAt,.55f);
        knuckle.x+=onTrigger ? .010f : .001f;
        finger(p(.033f,.016f,.014f),p(knuckle),p(h.indexAt),.0080f,skin,onTrigger ? mint : skin);
        finger(p(.034f,-.004f,.013f),p(.024f,-.004f,.038f),p(h.middleAt),.0082f,skin,h.squeeze>.02f ? mint : skin);
        finger(p(.034f,-.022f,.010f),p(.023f,-.023f,.033f),p(-.011f,-.023f,.022f),.0078f,skin,skin);
        finger(p(.033f,-.040f,.006f),p(.021f,-.041f,.026f),p(-.010f,-.041f,.014f),.0068f,skin,skin);
    }

    void beam(V3 from,V3 way,float length,bool good) {
        V3 rgb=good ? V3{.10f,.95f,.50f} : V3{.45f,.50f,.58f};
        tube(from+way*.03f,from+way*std::max(.05f,length),.0016f,rgb);
        ball(from+way*length,.007f,rgb);
    }
};
