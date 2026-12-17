#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <jni.h>
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
#include "hands.h"

namespace {
// What Navigator.sample gets: see frame() and pollControls().
constexpr int VALUES=37;
void check(XrResult result, const char* call) {
    if (XR_FAILED(result)) throw std::runtime_error(std::string(call)+" failed ("+std::to_string(result)+")");
}
#define XR(expr) check((expr), #expr)
constexpr XrPosef identity{{0,0,0,1},{0,0,0}};
XrVector3f rotated(XrQuaternionf q, XrVector3f v) {
    auto cross=[](XrVector3f a,XrVector3f b) -> XrVector3f {
        return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    };
    XrVector3f u{q.x,q.y,q.z}, a=cross(u,v), b=cross(u,a);
    return {v.x+2*(q.w*a.x+b.x),v.y+2*(q.w*a.y+b.y),v.z+2*(q.w*a.z+b.z)};
}

struct Surface {
    XrSwapchain chain{};
    int width{},height{};
    std::vector<XrSwapchainImageOpenGLESKHR> images;
    void create(XrSession session, int w, int h, int64_t format) {
        if(chain) {
            XR(xrDestroySwapchain(chain));
            chain=XR_NULL_HANDLE;
            images.clear();
        }
        width=w; height=h;
        XrSwapchainCreateInfo info{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        info.usageFlags=XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        info.format=format;
        info.width=w; info.height=h;
        info.sampleCount=info.faceCount=info.arraySize=info.mipCount=1;
        XR(xrCreateSwapchain(session,&info,&chain));
        uint32_t count;
        XR(xrEnumerateSwapchainImages(chain,0,&count,nullptr));
        images.resize(count,{XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
        XR(xrEnumerateSwapchainImages(chain,count,&count,
            reinterpret_cast<XrSwapchainImageBaseHeader*>(images.data())));
    }
    void upload(JNIEnv* env,jobject bitmap,XrSession session,int64_t format,std::vector<uint8_t>* scratch) {
        AndroidBitmapInfo info{};
        if(AndroidBitmap_getInfo(env,bitmap,&info)!=0 || info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888)
            throw std::runtime_error("Invalid frame bitmap");
        if((int)info.width!=width || (int)info.height!=height) create(session,info.width,info.height,format);
        if(scratch) scratch->resize(info.stride*height);
        uint32_t index;
        XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
        XR(xrAcquireSwapchainImage(chain,&acquire,&index));
        XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
        wait.timeout=XR_INFINITE_DURATION;
        XR(xrWaitSwapchainImage(chain,&wait));
        void* pixels=nullptr;
        if (AndroidBitmap_lockPixels(env,bitmap,&pixels)!=0)
            throw std::runtime_error("Invalid frame bitmap");
        // JPEG rows are top-first, unlike OpenGL. Preserve all source pixels and
        // let the compositor handle the convergence crop without resampling.
        if(scratch) {
            for(int row=0;row<height;row++)
                memcpy(scratch->data()+row*info.stride,
                       static_cast<uint8_t*>(pixels)+(height-1-row)*info.stride,width*4);
            pixels=scratch->data();
        }
        glBindTexture(GL_TEXTURE_2D,images[index].image);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,info.stride/4);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,width,height,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
        AndroidBitmap_unlockPixels(env,bitmap);
        glFlush();
        if (glGetError()!=GL_NO_ERROR) throw std::runtime_error("Texture upload failed");
        XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        XR(xrReleaseSwapchainImage(chain,&release));
    }
    // One eye out of the film's texture (both are next to each other in it).
    void show(GLuint program,GLuint framebuffer,GLuint film,const float* matrix,int eye,int size,XrSession session,int64_t format) {
        if(size!=width || size!=height) create(session,size,size,format);
        uint32_t index;
        XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
        XR(xrAcquireSwapchainImage(chain,&acquire,&index));
        XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
        wait.timeout=XR_INFINITE_DURATION;
        XR(xrWaitSwapchainImage(chain,&wait));
        glBindFramebuffer(GL_FRAMEBUFFER,framebuffer);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,images[index].image,0);
        glViewport(0,0,width,height);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_CULL_FACE);
        glUseProgram(program);
        glUniformMatrix4fv(glGetUniformLocation(program,"turn"),1,GL_FALSE,matrix);
        glUniform2f(glGetUniformLocation(program,"side"),eye*.5f,.5f/size);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES,film);
        glBindVertexArray(0);
        glDrawArrays(GL_TRIANGLES,0,3);
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glFlush();
        if(glGetError()!=GL_NO_ERROR) throw std::runtime_error("Showing the film failed");
        XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        XR(xrReleaseSwapchainImage(chain,&release));
    }
    XrCompositionLayerQuad quad(XrSpace space,XrPosef pose,float w,float distance,XrEyeVisibility eye) {
        XrVector3f offset=rotated(pose.orientation,{0,0,-distance});
        pose.position.x+=offset.x; pose.position.y+=offset.y; pose.position.z+=offset.z;
        XrCompositionLayerQuad layer{XR_TYPE_COMPOSITION_LAYER_QUAD};
        layer.space=space;
        layer.eyeVisibility=eye;
        layer.pose=pose;
        layer.size={w,w*height/width};
        layer.subImage.swapchain=chain;
        layer.subImage.imageRect.extent={width,height};
        return layer;
    }
};

struct App {
    JNIEnv* env;
    jobject activity;
    EGLDisplay display=EGL_NO_DISPLAY;
    EGLContext context=EGL_NO_CONTEXT;
    EGLSurface surface=EGL_NO_SURFACE;
    XrInstance instance{};
    XrSession session{};
    XrSpace base{},view{};
    XrActionSet actions{};
    XrAction left{},right{},trigger{},grip{},buttons[6]{},clutch{},openJaw{},handPose{};
    XrSpace handSpace{};
    XrAction aim{},leftPose{},touches[10]{};
    XrSpace aimSpace{},leftSpace{};
    Hand hands[2];                                    // left, right
    bool pointing=false;
    V3 aimAt{},aimWay{};
    HandPainter painter;
    XrHandTrackerEXT trackers[2]{};                   // (with a controller in the hand: from its touch sensors)
    PFN_xrCreateHandTrackerEXT createTracker=nullptr;
    PFN_xrLocateHandJointsEXT locateJoints=nullptr;
    bool tracking=false,fromController=false,holdsShape=false,toldJoints=false;
    XrTime lastAlign[2]{};
    jfieldID tagUpdate,tagMask,fitFields[3];
    V3 ahead{0,0,-1},eyesAt{};
    Surface handPanels[2];
    GLuint film=0,filmProgram=0,filmTarget=0;
    jfieldID videoField,matrixField,pixelsField;
    jfieldID reach,hoverGood;
    XrSessionState state=XR_SESSION_STATE_UNKNOWN;
    bool running=false, floor=false, anchored=false, haveHud=false;
    int current=-1, priorButtons=0;
    XrPosef anchor=identity;
    XrQuaternionf capture=identity.orientation;
    Surface panels[4];
    bool stereo=false;
    float halfAngle=1.f;
    jfieldID settings,menuUpdate,hudDistance,hudScale;
    int64_t format{};
    std::vector<uint8_t> scratch;
    jfieldID destroyed,resumed,viewField,rotation,bitmaps[3];
    jmethodID sample,dispose;
    jfloatArray values;

    App(JNIEnv* e,jobject obj):env(e),activity(obj) {}
    ~App() {
        if(session) xrDestroySession(session);
        if(instance) xrDestroyInstance(instance);
        if(display!=EGL_NO_DISPLAY) {
            eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
            if(surface!=EGL_NO_SURFACE) eglDestroySurface(display,surface);
            if(context!=EGL_NO_CONTEXT) eglDestroyContext(display,context);
            eglTerminate(display);
        }
    }

    void init() {
        jclass type=env->GetObjectClass(activity);
        jclass frame=env->FindClass("org/robotnavigator/quest/Navigator$Frame");
        destroyed=env->GetFieldID(type,"destroyed","Z");
        resumed=env->GetFieldID(type,"resumed","Z");
        settings=env->GetFieldID(type,"settings","Z");
        menuUpdate=env->GetFieldID(type,"menuUpdate","Landroid/graphics/Bitmap;");
        hudDistance=env->GetFieldID(type,"hudDistance","F");
        reach=env->GetFieldID(type,"reach","F");
        tagUpdate=env->GetFieldID(type,"tagUpdate","Landroid/graphics/Bitmap;");
        tagMask=env->GetFieldID(type,"tagMask","I");
        fitFields[0]=env->GetFieldID(type,"fitUp","F");
        fitFields[1]=env->GetFieldID(type,"fitForward","F");
        fitFields[2]=env->GetFieldID(type,"fitTilt","F");
        hoverGood=env->GetFieldID(type,"hoverGood","Z");
        hudScale=env->GetFieldID(type,"hudScale","F");
        sample=env->GetMethodID(type,"sample","([F)Lorg/robotnavigator/quest/Navigator$Frame;");
        dispose=env->GetMethodID(frame,"dispose","()V");
        viewField=env->GetFieldID(frame,"view","I");
        rotation=env->GetFieldID(frame,"rotation","[F");
        const char* names[]={"left","right","hud"};
        for(int i=0;i<3;i++) bitmaps[i]=env->GetFieldID(frame,names[i],"Landroid/graphics/Bitmap;");
        values=env->NewFloatArray(VALUES);
        if(env->ExceptionCheck()) throw std::runtime_error("JNI initialization failed");

        JavaVM* vm;
        env->GetJavaVM(&vm);
        PFN_xrInitializeLoaderKHR loader=nullptr;
        XR(xrGetInstanceProcAddr(XR_NULL_HANDLE,"xrInitializeLoaderKHR",
                                 reinterpret_cast<PFN_xrVoidFunction*>(&loader)));
        XrLoaderInitInfoAndroidKHR loaderInfo{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
        loaderInfo.applicationVM=vm;
        loaderInfo.applicationContext=activity;
        XR(loader(reinterpret_cast<XrLoaderInitInfoBaseHeaderKHR*>(&loaderInfo)));
        XrInstanceCreateInfoAndroidKHR android{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
        android.applicationVM=vm;
        android.applicationActivity=activity;
        XrInstanceCreateInfo info{XR_TYPE_INSTANCE_CREATE_INFO};
        info.next=&android;
        strcpy(info.applicationInfo.applicationName,"Robot Navigator");
        info.applicationInfo.applicationVersion=1;
        info.applicationInfo.apiVersion=XR_MAKE_VERSION(1,0,0);
        std::vector<const char*> ext={XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME,XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME};
        uint32_t known=0;
        XR(xrEnumerateInstanceExtensionProperties(nullptr,0,&known,nullptr));
        std::vector<XrExtensionProperties> all(known,{XR_TYPE_EXTENSION_PROPERTIES});
        XR(xrEnumerateInstanceExtensionProperties(nullptr,known,&known,all.data()));
        auto wish=[&](const char* name) {
            for(auto& e:all) if(!strcmp(e.extensionName,name)) { ext.push_back(name); return true; }
            return false;
        };
        tracking=wish(XR_EXT_HAND_TRACKING_EXTENSION_NAME);
        fromController=tracking && wish(XR_EXT_HAND_TRACKING_DATA_SOURCE_EXTENSION_NAME);
        holdsShape=tracking && wish(XR_EXT_HAND_JOINTS_MOTION_RANGE_EXTENSION_NAME);
        info.enabledExtensionCount=ext.size(); info.enabledExtensionNames=ext.data();
        XR(xrCreateInstance(&info,&instance));
        XrSystemGetInfo systemInfo{XR_TYPE_SYSTEM_GET_INFO};
        systemInfo.formFactor=XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        XrSystemId system;
        XR(xrGetSystem(instance,&systemInfo,&system));
        PFN_xrGetOpenGLESGraphicsRequirementsKHR requirements=nullptr;
        XR(xrGetInstanceProcAddr(instance,"xrGetOpenGLESGraphicsRequirementsKHR",
                                 reinterpret_cast<PFN_xrVoidFunction*>(&requirements)));
        XrGraphicsRequirementsOpenGLESKHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
        XR(requirements(instance,system,&req));
        display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if(!eglInitialize(display,nullptr,nullptr)) throw std::runtime_error("EGL unavailable");
        const EGLint configAttrs[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,
            EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,EGL_BLUE_SIZE,8,EGL_ALPHA_SIZE,8,EGL_NONE};
        EGLConfig config;
        EGLint count;
        if(!eglChooseConfig(display,configAttrs,&config,1,&count) || count!=1)
            throw std::runtime_error("No GLES 3 configuration");
        const EGLint ctxAttrs[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE};
        const EGLint surfAttrs[]={EGL_WIDTH,16,EGL_HEIGHT,16,EGL_NONE};
        context=eglCreateContext(display,config,EGL_NO_CONTEXT,ctxAttrs);
        surface=eglCreatePbufferSurface(display,config,surfAttrs);
        if(!eglMakeCurrent(display,surface,surface,context)) throw std::runtime_error("EGL context failed");
        XrGraphicsBindingOpenGLESAndroidKHR binding{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
        binding.display=display; binding.config=config; binding.context=context;
        XrSessionCreateInfo sessionInfo{XR_TYPE_SESSION_CREATE_INFO};
        sessionInfo.next=&binding;
        sessionInfo.systemId=system;
        XR(xrCreateSession(instance,&sessionInfo,&session));
        XrReferenceSpaceCreateInfo space{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
        space.poseInReferenceSpace=identity;
        space.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_VIEW;
        XR(xrCreateReferenceSpace(session,&space,&view));
        space.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_STAGE;
        floor=XR_SUCCEEDED(xrCreateReferenceSpace(session,&space,&base));
        if(!floor) {
            space.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_LOCAL;
            XR(xrCreateReferenceSpace(session,&space,&base));
        }
        uint32_t n;
        XR(xrEnumerateSwapchainFormats(session,0,&n,nullptr));
        std::vector<int64_t> formats(n);
        XR(xrEnumerateSwapchainFormats(session,n,&n,formats.data()));
        format=std::find(formats.begin(),formats.end(),GL_SRGB8_ALPHA8)!=formats.end()
            ? GL_SRGB8_ALPHA8 : GL_RGBA8;
        panels[2].create(session,1280,896,format);
        uint32_t eyes=0;
        XrViewConfigurationView config2[2]={{XR_TYPE_VIEW_CONFIGURATION_VIEW},{XR_TYPE_VIEW_CONFIGURATION_VIEW}};
        XR(xrEnumerateViewConfigurationViews(instance,system,XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,2,&eyes,config2));
        int w=std::min(config2[0].recommendedImageRectWidth,2048u),h=std::min(config2[0].recommendedImageRectHeight,2208u);
        for(auto& panel:handPanels) panel.create(session,w,h,format);
        startFilm(type);
        loadHands();
        painter.size(w,h,format);
        startTracking(system);
        bindActions();
    }

    XrPath path(const char* name) {
        XrPath result;
        XR(xrStringToPath(instance,name,&result));
        return result;
    }
    void bindActions() {
        XrActionSetCreateInfo set{XR_TYPE_ACTION_SET_CREATE_INFO};
        strcpy(set.actionSetName,"navigation");
        strcpy(set.localizedActionSetName,"Navigation");
        XR(xrCreateActionSet(instance,&set,&actions));
        std::vector<XrActionSuggestedBinding> bindings;
        auto add=[&](XrAction& action,XrActionType kind,const char* name,const char* input) {
            XrActionCreateInfo info{XR_TYPE_ACTION_CREATE_INFO};
            info.actionType=kind;
            strcpy(info.actionName,name); strcpy(info.localizedActionName,name);
            XR(xrCreateAction(actions,&info,&action));
            bindings.push_back({action,path(input)});
        };
        add(left,XR_ACTION_TYPE_VECTOR2F_INPUT,"move","/user/hand/left/input/thumbstick");
        add(right,XR_ACTION_TYPE_VECTOR2F_INPUT,"look","/user/hand/right/input/thumbstick");
        add(trigger,XR_ACTION_TYPE_FLOAT_INPUT,"enable","/user/hand/right/input/trigger/value");
        add(grip,XR_ACTION_TYPE_FLOAT_INPUT,"pause","/user/hand/left/input/squeeze/value");
        add(buttons[0],XR_ACTION_TYPE_BOOLEAN_INPUT,"camera","/user/hand/right/input/a/click");
        add(buttons[1],XR_ACTION_TYPE_BOOLEAN_INPUT,"depth","/user/hand/right/input/b/click");
        add(buttons[2],XR_ACTION_TYPE_BOOLEAN_INPUT,"data","/user/hand/left/input/x/click");
        add(buttons[3],XR_ACTION_TYPE_BOOLEAN_INPUT,"recenter","/user/hand/left/input/y/click");
        add(buttons[4],XR_ACTION_TYPE_BOOLEAN_INPUT,"settings","/user/hand/right/input/thumbstick/click");
        add(buttons[5],XR_ACTION_TYPE_BOOLEAN_INPUT,"arm_mode","/user/hand/left/input/thumbstick/click");
        add(clutch,XR_ACTION_TYPE_FLOAT_INPUT,"clutch","/user/hand/right/input/squeeze/value");
        add(openJaw,XR_ACTION_TYPE_FLOAT_INPUT,"open_jaw","/user/hand/left/input/trigger/value");
        add(handPose,XR_ACTION_TYPE_POSE_INPUT,"right_hand","/user/hand/right/input/grip/pose");
        add(leftPose,XR_ACTION_TYPE_POSE_INPUT,"left_hand","/user/hand/left/input/grip/pose");
        add(aim,XR_ACTION_TYPE_POSE_INPUT,"point","/user/hand/right/input/aim/pose");
        // Where the fingers rest: per hand the trigger, stick, lower and upper button, and the bare plate.
        const char* spots[]={"/user/hand/left/input/trigger/touch","/user/hand/left/input/thumbstick/touch",
            "/user/hand/left/input/x/touch","/user/hand/left/input/y/touch",
            "/user/hand/right/input/trigger/touch","/user/hand/right/input/thumbstick/touch",
            "/user/hand/right/input/a/touch","/user/hand/right/input/b/touch",
            "/user/hand/left/input/thumbrest/touch","/user/hand/right/input/thumbrest/touch"};
        for(int i=0;i<10;i++) add(touches[i],XR_ACTION_TYPE_BOOLEAN_INPUT,("touch_"+std::to_string(i)).c_str(),spots[i]);
        XrInteractionProfileSuggestedBinding profile{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        profile.interactionProfile=path("/interaction_profiles/oculus/touch_controller");
        profile.countSuggestedBindings=bindings.size();
        profile.suggestedBindings=bindings.data();
        if(XR_FAILED(xrSuggestInteractionProfileBindings(instance,&profile))) {
            profile.countSuggestedBindings-=2;        // (perhaps it knows no thumb rest: then without)
            XR(xrSuggestInteractionProfileBindings(instance,&profile));
        }
        XrSessionActionSetsAttachInfo attach{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
        attach.actionSets=&actions; attach.countActionSets=1;
        XR(xrAttachSessionActionSets(session,&attach));
        XrActionSpaceCreateInfo space{XR_TYPE_ACTION_SPACE_CREATE_INFO};
        space.action=handPose;
        space.poseInActionSpace=identity;
        XR(xrCreateActionSpace(session,&space,&handSpace));
        space.action=leftPose;
        XR(xrCreateActionSpace(session,&space,&leftSpace));
        space.action=aim;
        XR(xrCreateActionSpace(session,&space,&aimSpace));
    }

    int pollControls(float* v,XrTime at) {
        XrActiveActionSet active{actions,XR_NULL_PATH};
        XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO};
        sync.countActiveActionSets=1; sync.activeActionSets=&active;
        if(xrSyncActions(session,&sync)!=XR_SUCCESS) { v[0]=0; return 0; }
        XrActionStateGetInfo get{XR_TYPE_ACTION_STATE_GET_INFO};
        auto stick=[&](XrAction action,float* out) {
            get.action=action;
            XrActionStateVector2f s{XR_TYPE_ACTION_STATE_VECTOR2F};
            XR(xrGetActionStateVector2f(session,&get,&s));
            if(s.isActive) {out[0]=s.currentState.x; out[1]=s.currentState.y;}
            return s.isActive;
        };
        auto value=[&](XrAction action) {
            get.action=action;
            XrActionStateFloat s{XR_TYPE_ACTION_STATE_FLOAT};
            XR(xrGetActionStateFloat(session,&get,&s));
            return s.isActive ? s.currentState : -1.f;
        };
        bool l=stick(left,v+2),r=stick(right,v+4);
        v[6]=l && r ? value(trigger) : -1.f;
        int bits=value(grip)>.7f ? 16 : 0;
        v[22]=-1;
        v[23]=value(openJaw);
        get.action=handPose;
        XrActionStatePose pose{XR_TYPE_ACTION_STATE_POSE};
        XR(xrGetActionStatePose(session,&get,&pose));
        if(pose.isActive && v[6]>=0 && v[23]>=0) {
            XrSpaceLocation hand{XR_TYPE_SPACE_LOCATION};
            constexpr auto valid=XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT |
                                 XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;
            if(XR_SUCCEEDED(xrLocateSpace(handSpace,base,at,&hand)) && (hand.locationFlags & valid)==valid) {
                auto p=hand.pose.position;
                auto q=hand.pose.orientation;
                v[22]=value(clutch);
                float sample[]={p.x,p.y,p.z,q.x,q.y,q.z,q.w};
                std::copy(sample,sample+7,v+24);
            }
        }
        for(int i=0;i<6;i++) {
            get.action=buttons[i];
            XrActionStateBoolean s{XR_TYPE_ACTION_STATE_BOOLEAN};
            XR(xrGetActionStateBoolean(session,&get,&s));
            if(s.isActive && s.currentState) bits |= (i>=4 ? 2<<i : 1<<i);
        }
        v[1]=bits;
        feel(v,bits,at);
        return bits;
    }

    // Where the headset's video chip puts the pictures, and how they get from there onto the layers.
    void startFilm(jclass type) {
        jclass frame=env->FindClass("org/robotnavigator/quest/Navigator$Frame");
        videoField=env->GetFieldID(frame,"video","Z");
        matrixField=env->GetFieldID(frame,"matrix","[F");
        pixelsField=env->GetFieldID(frame,"pixels","I");
        glGenTextures(1,&film);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES,film);
        for(GLenum k:{GL_TEXTURE_MIN_FILTER,GL_TEXTURE_MAG_FILTER}) glTexParameteri(GL_TEXTURE_EXTERNAL_OES,k,GL_LINEAR);
        for(GLenum k:{GL_TEXTURE_WRAP_S,GL_TEXTURE_WRAP_T}) glTexParameteri(GL_TEXTURE_EXTERNAL_OES,k,GL_CLAMP_TO_EDGE);
        glGenFramebuffers(1,&filmTarget);
        filmProgram=HandPainter::link(
            "#version 300 es\nout vec2 at;void main(){vec2 p=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);at=p;"
            "gl_Position=vec4(p*2.-1.,0.,1.);}",
            "#version 300 es\n#extension GL_OES_EGL_image_external_essl3 : require\nprecision highp float;in vec2 at;"
            "uniform samplerExternalOES picture;uniform mat4 turn;uniform vec2 side;out vec4 o;"
            "void main(){float x=side.x+clamp(at.x*.5,side.y*.5,.5-side.y*.5);"
            "vec3 c=texture(picture,(turn*vec4(x,at.y,0.,1.)).xy).rgb;"      // (the layer wants linear light)
            "o=vec4(mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c)),1.);}");
        env->CallVoidMethod(activity,env->GetMethodID(type,"filmTexture","(I)V"),jint(film));
        if(env->ExceptionCheck() || glGetError()!=GL_NO_ERROR) throw std::runtime_error("The film could not be set up");
    }
    void loadHands() {
        jclass type=env->GetObjectClass(activity);
        jobject assets=env->CallObjectMethod(activity,env->GetMethodID(type,"getAssets","()Landroid/content/res/AssetManager;"));
        AAsset* file=AAssetManager_open(AAssetManager_fromJava(env,assets),"models.bin",AASSET_MODE_BUFFER);
        if(!file) throw std::runtime_error("models.bin is missing");
        painter.init(static_cast<const uint8_t*>(AAsset_getBuffer(file)),AAsset_getLength(file));
        AAsset_close(file);
        jmethodID picture=env->GetMethodID(type,"picture","(Ljava/lang/String;)Landroid/graphics/Bitmap;");
        for(int k=0;k<2;k++) {
            jobject bitmap=env->CallObjectMethod(activity,picture,env->NewStringUTF(k ? "controller_right.png" : "controller_left.png"));
            if(env->ExceptionCheck() || !bitmap) throw std::runtime_error("The controllers' picture is missing");
            pixels(bitmap,[&](int w,int h,const void* rgba,int stride) { painter.picture(k==1,w,h,rgba,stride); });
            env->DeleteLocalRef(bitmap);
        }
    }
    template<class F> void pixels(jobject bitmap,F use) {
        AndroidBitmapInfo info{};
        void* rgba=nullptr;
        if(AndroidBitmap_getInfo(env,bitmap,&info)!=0 || info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888 ||
           AndroidBitmap_lockPixels(env,bitmap,&rgba)!=0) throw std::runtime_error("Invalid picture");
        use(info.width,info.height,rgba,info.stride);
        AndroidBitmap_unlockPixels(env,bitmap);
    }
    // The fingers as the headset itself works them out. If anything is missing, the simple hands are drawn.
    void startTracking(XrSystemId system) {
        XrSystemHandTrackingPropertiesEXT can{XR_TYPE_SYSTEM_HAND_TRACKING_PROPERTIES_EXT};
        XrSystemProperties properties{XR_TYPE_SYSTEM_PROPERTIES,&can};
        if(tracking) tracking=XR_SUCCEEDED(xrGetSystemProperties(instance,system,&properties)) && can.supportsHandTracking;
        if(tracking) {
            xrGetInstanceProcAddr(instance,"xrCreateHandTrackerEXT",reinterpret_cast<PFN_xrVoidFunction*>(&createTracker));
            xrGetInstanceProcAddr(instance,"xrLocateHandJointsEXT",reinterpret_cast<PFN_xrVoidFunction*>(&locateJoints));
            tracking=createTracker && locateJoints;
        }
        for(int k=0;tracking && k<2;k++) {
            XrHandTrackingDataSourceEXT source=XR_HAND_TRACKING_DATA_SOURCE_CONTROLLER_EXT;
            XrHandTrackingDataSourceInfoEXT from{XR_TYPE_HAND_TRACKING_DATA_SOURCE_INFO_EXT};
            from.requestedDataSourceCount=1;
            from.requestedDataSources=&source;
            XrHandTrackerCreateInfoEXT make{XR_TYPE_HAND_TRACKER_CREATE_INFO_EXT};
            if(fromController) make.next=&from;
            make.hand=k ? XR_HAND_RIGHT_EXT : XR_HAND_LEFT_EXT;
            make.handJointSet=XR_HAND_JOINT_SET_DEFAULT_EXT;
            XrResult result=createTracker(session,&make,&trackers[k]);
            if(XR_FAILED(result)) {
                tracking=false;
                __android_log_print(ANDROID_LOG_WARN,"Navigator","no hand tracker (%d)",result);
            }
        }
        __android_log_print(ANDROID_LOG_INFO,"Navigator","fingers: tracking %d, from the controller %d, shape %d",
                            tracking,fromController,holdsShape);
    }
    void locateFingers(Hand& h,int k,XrTime at) {
        h.jointed=false;
        if(!tracking || !h.tracked) return;
        XrHandJointLocationEXT joints[XR_HAND_JOINT_COUNT_EXT];
        XrHandJointLocationsEXT found{XR_TYPE_HAND_JOINT_LOCATIONS_EXT};
        found.jointCount=XR_HAND_JOINT_COUNT_EXT;
        found.jointLocations=joints;
        XrHandJointsMotionRangeInfoEXT range{XR_TYPE_HAND_JOINTS_MOTION_RANGE_INFO_EXT};
        range.handJointsMotionRange=XR_HAND_JOINTS_MOTION_RANGE_CONFORMING_TO_CONTROLLER_EXT;
        XrHandJointsLocateInfoEXT locate{XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT};
        if(holdsShape) locate.next=&range;
        locate.baseSpace=base;
        locate.time=at;
        XrResult result=locateJoints(trackers[k],&locate,&found);
        constexpr auto valid=XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        bool good=XR_SUCCEEDED(result) && found.isActive;
        for(int i=0;good && i<25;i++) {
            good=(joints[i+1].locationFlags & valid)==valid;                  // (0 is the palm)
            h.joints[i]=joints[i+1].pose;
        }
        // A hand that is not at its controller is a mix-up.
        auto a=h.pose.position;
        auto b=h.joints[0].position;
        h.jointed=good && std::hypot(a.x-b.x,a.y-b.y,a.z-b.z)<.25f;
        if(h.jointed && at-lastAlign[k]>3'000'000'000LL) {
            // For lining the controllers up with the hands: where the joints are, as seen from the controller's grip
            // pose (metres), with what the fingers touch. (adb logcat -s Navigator)
            lastAlign[k]=at;
            auto local=[&](int i) {
                auto p=h.joints[i].position;
                V3 d=V3{p.x,p.y,p.z}-V3{a.x,a.y,a.z};
                auto q=h.pose.orientation;
                XrQuaternionf back{-q.x,-q.y,-q.z,q.w};
                return HandPainter::turned(back,d);
            };
            V3 w=local(0),t=local(4),i=local(9),m=local(14),mk=local(11);
            __android_log_print(ANDROID_LOG_INFO,"Navigator",
                "align hand %d wrist %.4f %.4f %.4f thumbtip %.4f %.4f %.4f indextip %.4f %.4f %.4f middletip %.4f %.4f %.4f "
                "middleknuckle %.4f %.4f %.4f | index %d pull %.2f squeeze %.2f stick %d low %d high %d rest %d",
                k,w.x,w.y,w.z,t.x,t.y,t.z,i.x,i.y,i.z,m.x,m.y,m.z,mk.x,mk.y,mk.z,h.index,h.pull,h.squeeze,h.stick,h.low,h.high,h.rest);
        }
        if(!toldJoints && (h.jointed || at%64==0)) {
            toldJoints=h.jointed;
            __android_log_print(ANDROID_LOG_INFO,"Navigator","fingers of hand %d: result %d, active %d, used %d",k,result,
                                found.isActive,h.jointed);
        }
    }

    // For drawing the controllers and fingers, and where the right one points.
    void feel(float* v,int bits,XrTime at) {
        XrActionStateGetInfo get{XR_TYPE_ACTION_STATE_GET_INFO};
        auto on=[&](int i) {
            get.action=touches[i];
            XrActionStateBoolean s{XR_TYPE_ACTION_STATE_BOOLEAN};
            return XR_SUCCEEDED(xrGetActionStateBoolean(session,&get,&s)) && s.isActive && s.currentState;
        };
        auto much=[&](XrAction action) {
            get.action=action;
            XrActionStateFloat s{XR_TYPE_ACTION_STATE_FLOAT};
            return XR_SUCCEEDED(xrGetActionStateFloat(session,&get,&s)) && s.isActive ? s.currentState : 0.f;
        };
        auto where=[&](XrSpace space,XrPosef& pose) {
            constexpr auto valid=XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
            XrSpaceLocation found{XR_TYPE_SPACE_LOCATION};
            if(XR_FAILED(xrLocateSpace(space,base,at,&found)) || (found.locationFlags & valid)!=valid) return false;
            pose=found.pose;
            return true;
        };
        hands[0].tracked=where(leftSpace,hands[0].pose);
        hands[1].tracked=where(handSpace,hands[1].pose);
        for(int k=0;k<2;k++) {
            Hand& h=hands[k];
            h.index=on(4*k); h.stick=on(4*k+1); h.low=on(4*k+2); h.high=on(4*k+3); h.rest=on(8+k);
            h.stickX=v[2+2*k]; h.stickY=v[3+2*k];
        }
        hands[0].pull=much(openJaw); hands[0].squeeze=much(grip);
        hands[1].pull=much(trigger); hands[1].squeeze=much(clutch);
        hands[0].lowDown=bits&4; hands[0].highDown=bits&8; hands[0].stickDown=bits&64;
        hands[1].lowDown=bits&1; hands[1].highDown=bits&2; hands[1].stickDown=bits&32;
        for(int k=0;k<2;k++) {
            locateFingers(hands[k],k,at);
            // Looked at? A little harder to lose than to get, or the signs would flicker.
            auto q=hands[k].pose.position;
            V3 to=V3{q.x,q.y,q.z}-eyesAt;
            hands[k].looked=hands[k].tracked && dot(unit(to),ahead)>(hands[k].looked ? .87f : .91f) && dot(to,to)<.8f;
        }
        XrPosef ray;
        pointing=where(aimSpace,ray);
        if(pointing) {
            V3 way=HandPainter::turned(ray.orientation,{0,0,-1});
            aimAt={ray.position.x,ray.position.y,ray.position.z};
            aimWay=way;
            float pointer[]={aimAt.x,aimAt.y+(floor?0.f:1.62f),aimAt.z,way.x,way.y,way.z};
            std::copy(pointer,pointer+6,v+31);
        }
    }

    // Both controllers, and in the room the pointing beam, as a see-through layer over the picture from the PC.
    void paintHands(const XrView* eyes,XrCompositionLayerProjectionView* out) {
        bool beam=pointing && current==4;
        float length=beam ? env->GetFloatField(activity,reach) : 0.f;
        bool good=beam && env->GetBooleanField(activity,hoverGood);
        for(int i=0;i<2;i++) {
            Surface& panel=handPanels[i];
            uint32_t index;
            XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            XR(xrAcquireSwapchainImage(panel.chain,&acquire,&index));
            XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wait.timeout=XR_INFINITE_DURATION;
            XR(xrWaitSwapchainImage(panel.chain,&wait));
            painter.begin(eyes[i]);
            for(int k=0;k<2;k++) painter.hand(hands[k],k==1);
            if(beam && length>0) painter.beam(aimAt,aimWay,length,good);
            for(int k=0;k<2;k++) painter.signs(hands[k],k==1);
            painter.end(panel.images[index].image);
            XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            XR(xrReleaseSwapchainImage(panel.chain,&release));
            out[i].type=XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
            out[i].pose=eyes[i].pose;
            out[i].fov=eyes[i].fov;
            out[i].subImage.swapchain=panel.chain;
            out[i].subImage.imageRect.extent={panel.width,panel.height};
        }
    }

    void update(float* v) {
        env->SetFloatArrayRegion(values,0,VALUES,v);
        jobject packet=env->CallObjectMethod(activity,sample,values);
        if(env->ExceptionCheck()) throw std::runtime_error("Frame processing failed");
        jobject menu=env->GetObjectField(activity,menuUpdate);
        if(menu) {
            panels[3].upload(env,menu,session,format,nullptr);
            env->DeleteLocalRef(menu);
        }
        jobject signs=env->GetObjectField(activity,tagUpdate);
        if(signs) {
            pixels(signs,[&](int w,int h,const void* rgba,int stride) { painter.tagPicture(w,h,rgba,stride); });
            env->DeleteLocalRef(signs);
        }
        painter.tagMask=env->GetIntField(activity,tagMask);
        HandPainter::fitUp=env->GetFloatField(activity,fitFields[0]);
        HandPainter::fitForward=env->GetFloatField(activity,fitFields[1]);
        HandPainter::fitTilt=env->GetFloatField(activity,fitFields[2])*3.14159265f/180;
        if(!packet) return;
        int next=env->GetIntField(packet,viewField);
        if(next==4) {
            auto array=(jfloatArray)env->GetObjectField(packet,rotation);
            float q[5];
            env->GetFloatArrayRegion(array,0,5,q);
            halfAngle=std::atan(q[4]);
            env->DeleteLocalRef(array);
            capture={q[0],q[1],q[2],q[3]};
        }
        if(current==4 && next!=4) anchored=false;
        current=next;
        bool pictured=false;
        if(env->GetBooleanField(packet,videoField)) {
            auto array=(jfloatArray)env->GetObjectField(packet,matrixField);
            float matrix[16];
            env->GetFloatArrayRegion(array,0,16,matrix);
            env->DeleteLocalRef(array);
            int size=env->GetIntField(packet,pixelsField);
            for(int k=0;k<2;k++) panels[k].show(filmProgram,filmTarget,film,matrix,k,size,session,format);
            stereo=true;
        }
        for(int i=0;i<3;i++) {
            jobject bitmap=env->GetObjectField(packet,bitmaps[i]);
            if(i==0) pictured=bitmap!=nullptr;
            if(i==1 && pictured) stereo=bitmap!=nullptr;
            if(bitmap) {
                panels[i].upload(env,bitmap,session,format,i==2 ? nullptr : &scratch);
                env->DeleteLocalRef(bitmap);
            }
        }
        env->CallVoidMethod(packet,dispose);
        env->DeleteLocalRef(packet);
        haveHud=true;
    }

    void frame() {
        XrFrameState timing{XR_TYPE_FRAME_STATE};
        XrFrameWaitInfo wait{XR_TYPE_FRAME_WAIT_INFO};
        XR(xrWaitFrame(session,&wait,&timing));
        XrFrameBeginInfo begin{XR_TYPE_FRAME_BEGIN_INFO};
        XR(xrBeginFrame(session,&begin));
        XrFrameEndInfo end{XR_TYPE_FRAME_END_INFO};
        end.displayTime=timing.predictedDisplayTime;
        end.environmentBlendMode=XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        XrCompositionLayerQuad layers[6];
        XrCompositionLayerProjection holding{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        XrCompositionLayerProjectionView handViews[2]{};
        XrCompositionLayerProjection world{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        XrCompositionLayerProjectionView projections[2]{};
        const XrCompositionLayerBaseHeader* refs[6];
        auto submit=[&](XrCompositionLayerQuad layer) {
            unsigned i=end.layerCount++;
            layers[i]=layer;
            refs[i]=reinterpret_cast<XrCompositionLayerBaseHeader*>(&layers[i]);
        };
        XrSpaceLocation head{XR_TYPE_SPACE_LOCATION};
        XR(xrLocateSpace(view,base,end.displayTime,&head));
        XrViewLocateInfo locate{XR_TYPE_VIEW_LOCATE_INFO};
        locate.viewConfigurationType=XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        locate.displayTime=end.displayTime; locate.space=base;
        XrViewState views{XR_TYPE_VIEW_STATE};
        XrView eyes[2]={{XR_TYPE_VIEW},{XR_TYPE_VIEW}};
        uint32_t count;
        XR(xrLocateViews(session,&locate,&views,2,&count,eyes));
        constexpr auto valid=XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        bool tracked=count==2 && (head.locationFlags & valid)==valid &&
            (views.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT);
        float v[VALUES]{};
        pointing=hands[0].tracked=hands[1].tracked=false;
        if(tracked && timing.shouldRender && state==XR_SESSION_STATE_FOCUSED && env->GetBooleanField(activity,resumed)) {
            v[0]=1;
            ahead=HandPainter::turned(head.pose.orientation,{0,0,-1});
            eyesAt={head.pose.position.x,head.pose.position.y,head.pose.position.z};
            int bits=pollControls(v,timing.predictedDisplayTime);
            if((bits & ~priorButtons) & 8) anchored=false;
            priorButtons=bits;
            auto p=head.pose.position;
            auto q=head.pose.orientation;
            auto x=rotated(q,{1,0,0}),y=rotated(q,{0,1,0});
            auto a=eyes[0].pose.position,b=eyes[1].pose.position;
            float ipd=std::hypot(a.x-b.x,a.y-b.y,a.z-b.z);
            float pose[]={p.x,p.y+(floor?0.f:1.62f),p.z,x.x,x.y,x.z,y.x,y.y,y.z,
                          std::clamp(ipd,.04f,.09f),q.x,q.y,q.z,q.w};
            std::copy(pose,pose+14,v+7);
            // Tight square frustum with a small guard band for head rotation.
            float extent=1.f;
            for(auto& eye:eyes)
                for(float angle:{eye.fov.angleLeft,eye.fov.angleRight,eye.fov.angleUp,eye.fov.angleDown})
                    extent=std::max(extent,std::abs(std::tan(angle)));
            v[21]=std::clamp(extent*1.05f,1.f,2.5f);
        }
        update(v);
        if(timing.shouldRender && tracked && haveHud) {
            if(!anchored) {
                auto back=rotated(head.pose.orientation,{0,0,1});
                float yaw=std::atan2(back.x,back.z)/2;
                anchor={{0,std::sin(yaw),0,std::cos(yaw)},head.pose.position};
                anchored=true;
            }
            bool god=current==4;
            if(god && stereo) {
                // The source images are full-resolution per-eye perspective renders.
                // Match the frustum and orientation used to capture this particular pair.
                world.space=base;
                world.viewCount=2;
                world.views=projections;
                for(int i=0;i<2;i++) {
                    auto& eye=projections[i];
                    eye.type=XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
                    eye.pose={capture,eyes[i].pose.position};
                    eye.fov={-halfAngle,halfAngle,halfAngle,-halfAngle};
                    eye.subImage.swapchain=panels[i].chain;
                    eye.subImage.imageRect.extent={panels[i].width,panels[i].height};
                }
                refs[end.layerCount++]=reinterpret_cast<XrCompositionLayerBaseHeader*>(&world);
            } else if(current>=0 && stereo) {
                for(int i=0;i<2;i++) {
                    auto layer=panels[i].quad(base,anchor,3.44f,2.6f,i?XR_EYE_VISIBILITY_RIGHT:XR_EYE_VISIBILITY_LEFT);
                    float fraction=current==0 ? .03f : current==1 ? .018f : .015f;
                    int crop=std::lround(fraction*panels[i].width);
                    layer.subImage.imageRect.extent.width-=crop;
                    if(!i) layer.subImage.imageRect.offset.x=crop;
                    submit(layer);
                }
            } else if(current>=0) submit(panels[0].quad(base,anchor,3.44f,2.6f,XR_EYE_VISIBILITY_BOTH));
            if(hands[0].tracked || hands[1].tracked) {
                paintHands(eyes,handViews);
                holding.layerFlags=XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                holding.space=base;
                holding.viewCount=2;
                holding.views=handViews;
                refs[end.layerCount++]=reinterpret_cast<XrCompositionLayerBaseHeader*>(&holding);
            }
            bool locked=god || current<0;
            float distance=god ? env->GetFloatField(activity,hudDistance) : 2.6f;
            float width=god ? 3.55f*std::sqrt(distance/2.4f)*env->GetFloatField(activity,hudScale)
                            : (locked ? 4.75f : 5.73f);
            auto hud=panels[2].quad(locked?view:base,locked?identity:anchor,width,distance,XR_EYE_VISIBILITY_BOTH);
            hud.layerFlags=XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            submit(hud);
            if(env->GetBooleanField(activity,settings) && panels[3].chain) {
                auto menu=panels[3].quad(view,identity,1.55f,2.2f,XR_EYE_VISIBILITY_BOTH);
                menu.layerFlags=XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                submit(menu);
            }
            end.layers=refs;
        }
        XR(xrEndFrame(session,&end));
    }

    void loop() {
        while(!env->GetBooleanField(activity,destroyed)) {
            for(;;) {
                XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
                XrResult result=xrPollEvent(instance,&event);
                if(result==XR_EVENT_UNAVAILABLE) break;
                XR(result);
                if(event.type==XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) return;
                if(event.type==XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) anchored=false;
                if(event.type!=XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) continue;
                state=reinterpret_cast<XrEventDataSessionStateChanged*>(&event)->state;
                if(state==XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo begin{XR_TYPE_SESSION_BEGIN_INFO};
                    begin.primaryViewConfigurationType=XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    XR(xrBeginSession(session,&begin));
                    running=true;
                    anchored=false;
                } else if(state==XR_SESSION_STATE_STOPPING) {
                    running=false;
                    XR(xrEndSession(session));
                } else if(state==XR_SESSION_STATE_EXITING || state==XR_SESSION_STATE_LOSS_PENDING) return;
            }
            if(running) frame();
            else usleep(20000);
        }
    }
};
}

extern "C" JNIEXPORT void JNICALL
Java_org_robotnavigator_quest_Navigator_runXR(JNIEnv* env,jobject activity) {
    try {
        App app(env,activity);
        app.init();
        app.loop();
    } catch(const std::exception& error) {
        __android_log_print(ANDROID_LOG_ERROR,"Navigator","%s",error.what());
        if(!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/RuntimeException"),error.what());
    }
}
