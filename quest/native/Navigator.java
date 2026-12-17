package org.robotnavigator.quest;

import android.app.Activity;
import android.graphics.*;
import android.net.wifi.WifiManager;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.view.WindowManager;
import android.widget.Toast;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;
import org.json.*;

public final class Navigator extends Activity {
    static { System.loadLibrary("navigator"); }
    private native void runXR();
    private volatile boolean destroyed, resumed;
    private volatile Link link;
    private volatile Input input;
    private final AtomicReference<Frame> pending = new AtomicReference<>();
    private final ArrayBlockingQueue<Frame> reusable = new ArrayBlockingQueue<>(3);
    private final ArrayBlockingQueue<Packet> latest = new ArrayBlockingQueue<>(6);
    private volatile Film<Frame> film;                // set by the native side once it can draw
    private volatile boolean needWhole=true;          // the next H.264 picture must stand alone
    private final ExecutorService rightEye = Executors.newSingleThreadExecutor();
    private volatile String shownHUD="";
    private volatile long lastShown, lastFresh;
    private long sampleStart;
    private int shownCount;
    private volatile int fps;
    private volatile String message = "Looking for a PC on Wi-Fi…";
    private volatile boolean connected;
    private String seed;
    private long forgetStart;
    private final Object pairingLock=new Object();
    private int pairingGeneration;
    private WifiManager.MulticastLock wifi;
    private static final String[] VIEWS = {"eyes","gripper","outside","overhead","god"};
    private static final String[] TITLES = {"Robot's eyes","Gripper","Outside","Overhead","In the room"};
    private int view=4, snap, reset, previous, pick, stop;   // (starts in the room, next to the robot)
    private boolean triggerReady;
    // For the native side: how far the pointing beam goes, and whether it is on something to pick up.
    private volatile float reach;
    private volatile boolean hoverGood;
    private volatile boolean holding;
    // The signs beside the buttons, for the native side: a picture of all ten when they change, and which ones to show.
    private Bitmap tagUpdate;
    private int tagMask;
    private String tagsDrawn="";
    private boolean previousGrip;
    private long connectedAt;
    private boolean depth, data, snapped, released, settings, adjusting;
    private volatile boolean readOnly, hasArm;
    private final ArmControls armControls=new ArmControls();
    private float hudDistance, hudScale;
    private Bitmap menuUpdate;
    private String shownMessage = "";

    @Override protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        hudDistance=getPreferences(0).getFloat("far",4f);       // (metres; nearer it seemed to hang at the feet)
        hudScale=getPreferences(0).getFloat("scale",1f);
        fitUp=getPreferences(0).getFloat("fitUp",FIT_UP);
        fitForward=getPreferences(0).getFloat("fitForward",FIT_FORWARD);
        fitTilt=getPreferences(0).getFloat("fitTilt",FIT_TILT);
        seed = getPreferences(0).getString("identity", null);
        if (seed == null) {
            seed = UUID.randomUUID().toString();
            getPreferences(0).edit().putString("identity", seed).apply();
        }
        WifiManager manager = (WifiManager)getApplicationContext().getSystemService(WIFI_SERVICE);
        if (manager != null) {
            wifi = manager.createMulticastLock("RobotNavigator");
            wifi.setReferenceCounted(false);
        }
        new Thread(this::decodeLoop, "Navigator decode").start();
        new Thread(this::network, "Navigator stream").start();
        new Thread(() -> {
            try { runXR(); }
            catch (RuntimeException e) {
                Log.e("Navigator", "OpenXR", e);
                runOnUiThread(() -> Toast.makeText(this, e.getMessage(), Toast.LENGTH_LONG).show());
            }
            runOnUiThread(this::finish);
        }, "Navigator OpenXR").start();
    }
    @Override protected void onResume() {
        super.onResume();
        if (wifi != null) wifi.acquire();
        resumed = true;
    }
    @Override protected void onPause() {
        resumed = false;
        input = null;
        Link current = link;
        if (current != null) new Thread(current::close, "Disconnect").start();
        if (wifi != null && wifi.isHeld()) wifi.release();
        super.onPause();
    }
    @Override protected void onDestroy() { destroyed = true; rightEye.shutdown(); super.onDestroy(); }

    private static final class Input {
        int view, snap, reset, mode, epoch, pick, stop;
        boolean depth, data, held;
        float[] state;
        long time;
        JSONObject request(String client, String ticket, boolean whole) throws JSONException {
            JSONObject q = new JSONObject().put("client",client).put("ticket",ticket).put("view",VIEWS[view])
                    .put("depth",depth).put("data",data).put("film","h264");
            if (whole) q.put("whole",true);
            if (view == 4) {
                JSONArray pose = new JSONArray();
                for (int i=7;i<16;i++) pose.put((double)state[i]);
                JSONObject observer=new JSONObject().put("pose",pose).put("ipd",state[16]).put("extent",state[21])
                    .put("side",mode==ArmControls.HAND ? 0 : axis(state[2]))
                    .put("forward",axis(state[mode==ArmControls.HAND ? 5 : 3]))     // (then the right stick walks)
                    .put("snap",snap).put("reset",reset).put("pick",pick).put("stop",stop)
                    .put("hold",mode!=ArmControls.HAND && state[22]>.55f);
                if (state[34]!=0 || state[35]!=0 || state[36]!=0) {
                    JSONArray aim=new JSONArray();
                    for (int i=31;i<37;i++) aim.put((double)state[i]);
                    observer.put("aim",aim);
                }
                q.put("observer",observer);
            }
            if (mode!=ArmControls.HAND) return q;
            // Taken over: the left stick drives, and while the right grip is held the robot's hand follows this one.
            int buttons=(int)state[1];
            q.put("manual",true).put("turn",axis(state[2])).put("drive",axis(state[3])).put("tilt",view==4 ? 0 : -axis(state[5]));
            if (held) {
                JSONObject a=new JSONObject().put("mode","hand").put("epoch",epoch)
                        .put("jaw",axis(state[23])-axis(state[6])).put("slow",(buttons&16)!=0);
                if ((buttons&3)==1) a.put("preset","ready");
                if ((buttons&3)==2) a.put("preset","fold");
                JSONArray values=new JSONArray();
                for (int k=24;k<=30;k++) values.put((double)state[k]);
                values.put(Math.atan2(-state[12],state[10]));
                q.put("arm",a.put("pose",values));
            }
            return q;
        }
    }
    private static double axis(float x) {
        return ArmControls.axis(x);
    }

    private void filmTexture(int name) { film=new Film<>(name); }   // (called by the native side, on its thread)

    private Bitmap picture(String name) throws IOException {        // (called by the native side)
        BitmapFactory.Options o=new BitmapFactory.Options();
        o.inScaled=false;
        o.inPreferredConfig=Bitmap.Config.ARGB_8888;
        try (InputStream in=getAssets().open(name)) { return BitmapFactory.decodeStream(in,null,o); }
    }

    // What every button does right now: left trigger, grip, stick, X, Y, then right trigger, grip, stick, A, B.
    private String[] tags() {
        if (settings) return new String[]{"","","","","", "","","Distance, size","Standard",""};
        if (!connected) return new String[]{"","","","X + Y: other PC","", "","","","",""};
        String y=view==4 ? "Go to the robot" : "Centre the screen", next=view==4 ? "Robot's cameras" : "Next camera";
        if (armControls.mode==ArmControls.HAND) {
            if (readOnly) return new String[]{"","","Press: automatic","Numbers",y, "","","","",""};          // (still stopping)
            boolean grip=previousGrip;
            return new String[]{"Open fingers","Slower","Drive. Press: automatic","Numbers",y,
                    "Close fingers",grip ? "Arm follows you" : "Hold: arm follows you",view==4 ? "Turn, walk" : "Tilt the head",
                    grip ? "Reach out" : next,grip ? "Fold the arm" : depth ? "X-ray off" : "X-ray: what it believes"};
        }
        if (view==4) return new String[]{"",readOnly ? "Stop the robot" : "","Walk. Press: take over","Numbers",y,
                holding && !readOnly ? "Put it back" : "Pick up, open, shut","Hold: move it","Turn",next,depth ? "X-ray off" : "X-ray: what it believes"};
        return new String[]{"","","Press: take over","Numbers",y, "","","",next,depth ? "X-ray off" : "X-ray: what it believes"};
    }
    private void drawTags() {
        tagUpdate=null;
        String[] words=tags();
        String all=String.join("|",words);
        if (all.equals(tagsDrawn)) return;
        tagsDrawn=all;
        Bitmap b=Bitmap.createBitmap(1024,480,Bitmap.Config.ARGB_8888);
        Canvas c=new Canvas(b);
        Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        p.setTextAlign(Paint.Align.CENTER);
        tagMask=0;
        for (int k=0;k<words.length;k++) {
            if (words[k].isEmpty()) continue;
            tagMask|=1<<k;
            int x=k/5*512, y=k%5*96;
            p.setStyle(Paint.Style.FILL);
            p.setColor(0xff101f2d);
            c.drawRoundRect(x+5,y+5,x+507,y+91,30,30,p);
            p.setStyle(Paint.Style.STROKE);
            p.setStrokeWidth(4);
            p.setColor(Frame.MINT);
            c.drawRoundRect(x+5,y+5,x+507,y+91,30,30,p);
            p.setStyle(Paint.Style.FILL);
            p.setColor(Frame.WHITE);
            p.setTextSize(52);
            p.setTextSize(Math.min(52f,52f*460/Math.max(1,p.measureText(words[k]))));
            c.drawText(words[k],x+256,y+48-(p.ascent()+p.descent())/2,p);
        }
        tagUpdate=b;
    }

    // A local layer remains responsive while an eye pair is still in flight.
    // Measured on this headset (see hands.h): how the controller models sit in the hands. The person can fine-tune it.
    static final float FIT_UP=.024f, FIT_FORWARD=.017f, FIT_TILT=-15f;
    private volatile float fitUp, fitForward, fitTilt;        // (read by the native side)
    private boolean fitting;                                    // which page of the settings: display, or controller fit

    private void settingsInput(float[] v, int edge) {
        boolean redraw=(edge & 32)!=0;
        if (redraw) settings=!settings;
        if (!settings) return;
        if ((edge & 2)!=0) { fitting=!fitting; redraw=true; }
        float x=v[4], y=v[5];
        boolean grip=v[22]>.55f;
        if (Math.max(Math.abs(x),Math.abs(y))<.3f) adjusting=false;
        if ((edge & 1)!=0 || (!adjusting && Math.max(Math.abs(x),Math.abs(y))>.7f)) {
            if (fitting) {
                if ((edge & 1)!=0) { fitUp=FIT_UP; fitForward=FIT_FORWARD; fitTilt=FIT_TILT; }
                else if (grip) fitTilt=Math.max(-45f,Math.min(30f,fitTilt+Math.copySign(3f,Math.abs(x)>Math.abs(y) ? x : y)));
                else if (Math.abs(x)>Math.abs(y)) fitForward=Math.max(-.05f,Math.min(.08f,fitForward+Math.copySign(.003f,x)));
                else fitUp=Math.max(-.05f,Math.min(.10f,fitUp+Math.copySign(.003f,y)));
                getPreferences(0).edit().putFloat("fitUp",fitUp).putFloat("fitForward",fitForward).putFloat("fitTilt",fitTilt).apply();
            } else {
                if ((edge & 1)!=0) { hudDistance=4f; hudScale=1f; }
                else if (Math.abs(x)>Math.abs(y))
                    hudDistance=Math.min(8f,Math.max(2f,hudDistance+Math.copySign(.5f,x)));
                else hudScale=Math.min(1.3f,Math.max(.7f,hudScale+Math.copySign(.1f,y)));
                getPreferences(0).edit().putFloat("far",hudDistance).putFloat("scale",hudScale).apply();
            }
            adjusting=redraw=true;
        }
        if (!redraw) return;
        Bitmap menu=Bitmap.createBitmap(800,440,Bitmap.Config.ARGB_8888);
        Canvas c=Frame.flipped(menu);
        Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setColor(0xfa101f2d);
        c.drawRoundRect(0,0,800,440,36,36,p);
        p.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        p.setTextAlign(Paint.Align.CENTER);
        p.setColor(Frame.MINT); p.setTextSize(34);
        c.drawText(fitting ? "CONTROLLER FIT   ·   B: display" : "DISPLAY   ·   B: controller fit",400,67,p);
        p.setColor(Frame.WHITE); p.setTextSize(36);
        if (fitting) {
            c.drawText(String.format(Locale.US,"↓  Up the handle   %+.1f cm  ↑",100*(fitUp-FIT_UP)),400,140,p);
            c.drawText(String.format(Locale.US,"←  Forward   %+.1f cm  →",100*(fitForward-FIT_FORWARD)),400,200,p);
            c.drawText(String.format(Locale.US,"Grip + stick: tilt   %+.0f°",fitTilt-FIT_TILT),400,260,p);
        } else {
            c.drawText(String.format(Locale.US,"←   Distance    %.1f m   →",hudDistance),400,152,p);
            c.drawText("↓   HUD size    "+Math.round(hudScale*100)+"%   ↑",400,222,p);
        }
        p.setColor(Frame.DIM); p.setTextSize(27);
        c.drawText(fitting ? "Move them until they sit in your hands   ·   A: as measured" : "Flick the right stick to adjust    ·    A to reset",400,318,p);
        c.drawText("Click the right stick to close",400,376,p);
        menuUpdate=menu;
    }

    // Called once per compositor frame. Controller polling never waits for a network reply.
    private Frame sample(float[] v) {
        long now = SystemClock.elapsedRealtime();
        boolean active = resumed && v[0] > 0;
        previousGrip = v[22]>.55f;
        int buttons = (int)v[1], edge = buttons & ~previous;
        previous = buttons;
        if (!active || !connected || now-lastFresh > 350) released = false;
        menuUpdate=null;
        if (active) {
            settingsInput(v,edge);
            if (settings || (edge & 32)!=0) {
                edge=0;
                released=false;
                Arrays.fill(v,2,6,0);
                v[6]=-1;
            }
        }
        if (active && (buttons & 12)==12 && !settings) {
            if (forgetStart==0) forgetStart=now;
            if (now-forgetStart>=2000) {
                forgetStart=now+60000;
                synchronized (pairingLock) {
                    pairingGeneration++;
                    getPreferences(0).edit().remove("pc").apply();
                    connected=false;
                    message="Saved PC forgotten · Pair again";
                    Link old=link;
                    if (old!=null) new Thread(old::close,"Forget PC").start();
                }
            }
            active=false;
            released=false;
        } else forgetStart=0;
        if (!active || !connected || now-lastFresh>350 || settings || readOnly || !hasArm)
            armControls.cancel();
        if (active) {
            if ((edge & 64)!=0 && connected) {        // take over, or hand back: at any time, from any view
                armControls.cycle();
                released=false;
            }
            if (armControls.mode==ArmControls.HAND && v[22]>.25f) edge &= ~3;
            if ((edge & 1)!=0) {
                view = (view+1)%VIEWS.length;
                reset++;
                armControls.cancel();
                released = triggerReady = false;
            }
            if ((edge & 2)!=0) depth = !depth;
            if ((edge & 4)!=0) data = !data;
            if ((edge & 8)!=0) reset++;
            if (view==4 && armControls.mode==ArmControls.OFF && (edge & 16)!=0) stop++;
            // In the room the trigger means: this one. Only a fresh pull counts.
            if (v[6]>=0 && v[6]<.25f) triggerReady=true;
            if (v[6]<0 || settings) triggerReady=false;
            if (view==4 && triggerReady && v[6]>.7f) {
                triggerReady=false;
                if (connected && now-lastFresh<=350 && armControls.mode==ArmControls.OFF) pick++;
            }
            if (view==4 && !snapped && Math.abs(v[4])>.7f) {
                snap += v[4]>0 ? 1 : -1;
                snapped = true;
            }
            if (Math.abs(v[4])<.25f) snapped = false;
            if (v[6]<.25f && v[6]>=0 && connected && now-lastFresh<=350) released = true;
            if (v[6]<0) released = false;
            Input i = new Input();
            i.view=view; i.snap=snap; i.reset=reset;
            i.depth=depth; i.data=data; i.pick=pick; i.stop=stop;
            i.mode=armControls.mode;
            boolean canMove=connected && !readOnly && !settings && now-lastFresh<=350;
            boolean engaged=armControls.sample(v,canMove && hasArm,buttons);
            i.epoch=armControls.epoch;
            i.held=engaged;
            i.time = now;
            i.state = v.clone();
            input = i;
        } else input = null;
        drawTags();
        Film<Frame> reel=film;
        if (reel!=null) {
            Frame shown=reel.newest(Frame::dispose);
            if (shown!=null) {
                shown.matrix=reel.matrix;
                Frame dropped=pending.getAndSet(shown);
                if (dropped!=null) dropped.dispose();
            }
        }
        Frame f = pending.getAndSet(null);
        if (f != null) {
            if (f.view==view && f.owner==link && now-f.sent<=2000 && connected) {
                lastShown=now;
                if (now-f.sent<=350) lastFresh=now;
                else { lastFresh=0; released=false; }
                shownHUD=f.hudKey;
                shownCount++;
                if (now-sampleStart>=1000) {
                    fps=(int)Math.round(1000.0*shownCount/(now-sampleStart));
                    shownCount=0;
                    sampleStart=now;
                }
                shownMessage="";
                return f;
            }
            f.dispose();
        }
        String text = connected && now-lastShown>2000 ? "Waiting for video…" : message;
        if ((!connected || now-lastShown>2000) && !shownMessage.equals(text)) {
            shownHUD = "";
            shownMessage = text;
            return new Frame(text);
        }
        return null;
    }

    private static final class Packet {
        final Link owner;
        final Input input;
        final long sent, received;
        final byte[] bytes;
        final JSONObject head;
        Packet(Link owner, Input input, long sent, JSONObject head, byte[] bytes) {
            this.owner=owner; this.input=input; this.sent=sent;
            this.head=head; this.bytes=bytes; received=SystemClock.elapsedRealtime();
        }
    }

    // TCP reads, JPEG decoding and compositor uploads run independently. One waiting
    // packet and one waiting decoded pair are enough, even when the network falls behind.
    private void decodeLoop() {
        while (!destroyed) {
            try {
                Packet packet=latest.poll(200,TimeUnit.MILLISECONDS);
                if (packet==null) continue;
                // (An H.264 picture is needed for the next one even if it is too late itself.)
                String kind=packet.head.isNull("film") ? "" : packet.head.optString("film");
                if (packet.owner!=link || (kind.isEmpty() && SystemClock.elapsedRealtime()-packet.sent>2000)) continue;
                Frame f=reusable.poll();
                if (f==null) f=new Frame(reusable);
                f.hint = SystemClock.elapsedRealtime()-connectedAt<30000;
                f.decode(packet, rightEye, fps, shownHUD);
                if (packet.owner!=link) { f.dispose(); continue; }
                int length=packet.head.getJSONArray("sizes").optInt(0);
                if (!kind.isEmpty() && length>0) {
                    if (needWhole && !kind.equals("whole")) { f.dispose(); continue; }
                    f.video=true;
                    try {
                        film.add(packet.bytes,0,length,packet.head.getInt("pixels"),kind.equals("whole"),f);
                        needWhole=false;
                    } catch (Exception e) {
                        needWhole=true;
                        film.close();
                        throw e;
                    }
                    continue;                         // it is shown when the video chip is done with it
                }
                Frame dropped=pending.getAndSet(f);
                if (dropped!=null) dropped.dispose();
            } catch (Exception e) {
                Log.w("Navigator","Dropped bad video frame",e);
            }
        }
    }

    private Input recentInput() {
        Input value=input;
        return value!=null && SystemClock.elapsedRealtime()-value.time<=120 ? value : null;
    }

    private void network() {
        String client = UUID.randomUUID().toString();
        while (!destroyed) {
            if (!resumed) { SystemClock.sleep(100); continue; }
            final int generation;
            final Link candidate;
            synchronized (pairingLock) {
                generation=pairingGeneration;
                link=candidate=new Link(seed,getPreferences(0).getString("pc",null),text -> message=text);
            }
            try (Link current=candidate) {
                current.connect(null);
                synchronized (pairingLock) {
                    if (generation!=pairingGeneration) continue;
                    getPreferences(0).edit().putString("pc",current.verified).apply();
                }
                String ticket=null;
                // Two requests on their way: the PC draws the next picture while it packs the last one.
                ArrayDeque<Input> asked=new ArrayDeque<>();
                ArrayDeque<Long> askedAt=new ArrayDeque<>();
                long lastAsk=0;
                while (resumed && !destroyed) {
                    long now=SystemClock.elapsedRealtime();
                    if (asked.size()<2) {
                        Input next=recentInput();
                        if (next!=null && (asked.isEmpty() || now-lastAsk>=16)) {
                            if (now-lastFresh>350) ticket=null;
                            current.send(next.request(client,ticket,needWhole).toString());
                            asked.add(next);
                            askedAt.add(now);
                            lastAsk=now;
                            continue;
                        }
                        if (asked.isEmpty()) { ticket=null; SystemClock.sleep(8); continue; }
                    }
                    Link.Header header=current.header();
                    JSONObject head=new JSONObject(new String(header.metadata,StandardCharsets.UTF_8));
                    readOnly=head.optBoolean("live");
                    hasArm=head.optJSONObject("arm")!=null;
                    ticket=head.getString("ticket");
                    reach=(float)head.optDouble("reach",0);
                    JSONObject hover=head.optJSONObject("hover");
                    hoverGood=hover!=null && hover.optBoolean("ok");
                    holding=head.optBoolean("holding");
                    if (!connected) connectedAt=SystemClock.elapsedRealtime();
                    Packet packet=new Packet(current,asked.poll(),askedAt.poll(),head,current.pictures(header));
                    connected=true;
                    if (!latest.offer(packet)) {      // hopelessly behind: start again with a whole picture
                        latest.clear();
                        needWhole=true;
                    }
                }
            } catch (Exception e) {
                message = e instanceof IOException && e.getMessage()!=null && e.getMessage().startsWith("PC ")
                        ? e.getMessage() : "Disconnected · Retrying…";
                if (resumed) Log.w("Navigator", "Connection interrupted", e);
            } finally {
                connected=hasArm=false;
                lastFresh=0;
                needWhole=true;
                link=null;
                latest.clear();
            }
            SystemClock.sleep(1200);
        }
    }

    private static final class Frame {
        int view = -1;
        Bitmap left, right, hud;
        final ArrayBlockingQueue<Frame> pool;
        final Bitmap[] buffers = new Bitmap[4];
        final Bitmap layer;
        long sent;
        Link owner;
        String hudKey;
        boolean hint;
        boolean video;                                // the picture is in the film's texture, not in left and right
        float[] matrix;
        int pixels;
        float[] rotation;
        static final int MINT = 0xff69e1c1, WHITE = 0xfff0f6fc, DIM = 0xffb3c6d6;
        final Paint pen = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        final Canvas canvas;
        Frame(ArrayBlockingQueue<Frame> pool) {
            this.pool = pool;
            layer = hud = Bitmap.createBitmap(1280,896,Bitmap.Config.ARGB_8888);
            canvas = flipped(hud);
            pen.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        }
        static Canvas flipped(Bitmap b) {
            Canvas c = new Canvas(b);
            c.scale(1,-1,0,b.getHeight()/2f); // OpenGL texture origin
            return c;
        }
        void panel(int x, int y, int w, int h) {
            pen.setColor(0xf0192632);
            canvas.drawRoundRect(x,y,x+w,y+h,18,18,pen);
        }
        void text(String line, int x, int y, int size, int color) {
            pen.setTextSize(size);
            pen.setColor(color);
            pen.setTextAlign(Paint.Align.CENTER);
            canvas.drawText(line,x,y,pen);
        }
        Frame(String message) {
            this((ArrayBlockingQueue<Frame>)null);
            panel(160,274,960,348);
            text("ROBOT  NAVIGATOR",640,355,36,MINT);
            text(message,640,460,Math.min(42,1500/Math.max(1,message.length())),WHITE);
            text("On your PC, open Robot Navigator and press Quest 3.",640,550,26,DIM);
        }
        Bitmap image(byte[] packet,int offset,int size,int slot) throws IOException {
            if (offset<0 || size<1 || size>packet.length-offset) throw new IOException("Truncated image");
            BitmapFactory.Options opt=new BitmapFactory.Options();
            opt.inJustDecodeBounds=true;
            BitmapFactory.decodeByteArray(packet,offset,size,opt);
            if (opt.outWidth<1 || opt.outWidth>1536 || opt.outHeight<1 || opt.outHeight>1536 || (slot!=3 && opt.outHeight!=opt.outWidth))
                throw new IOException("Invalid image dimensions");
            opt.inJustDecodeBounds=false;
            opt.inMutable=true;
            Bitmap old=buffers[slot];
            if (old!=null && old.getAllocationByteCount()>=4*opt.outWidth*opt.outHeight) opt.inBitmap=old;
            else if (old!=null) { old.recycle(); buffers[slot]=null; }
            Bitmap decoded=BitmapFactory.decodeByteArray(packet,offset,size,opt);
            if (decoded==null) throw new IOException("JPEG decode failed");
            buffers[slot]=decoded;
            return decoded;
        }
        void decode(Packet packet, ExecutorService decoder, int fps, String shown) throws Exception {
            Input i=packet.input;
            JSONObject head=packet.head;
            sent=packet.sent;
            owner=packet.owner;
            view=i.view;
            boolean god=view==4, live=head.optBoolean("live");
            rotation=god ? Arrays.copyOfRange(i.state,17,22) : null;
            JSONArray sizes=head.getJSONArray("sizes");
            boolean filmed=!head.isNull("film");
            video=false;
            pixels=head.optInt("pixels");
            int first=filmed ? sizes.optInt(0) : sizes.getInt(0);
            int second=!filmed && head.optBoolean("stereo", god || view==0) ? sizes.getInt(1) : 0;
            Future<Bitmap> other=second==0 ? null : decoder.submit(() -> image(packet.bytes,first,second,1));
            left=filmed ? null : image(packet.bytes,0,first,0);
            right=other==null ? null : other.get();
            String status=live ? head.getString("coverage") : god ? head.getString("task") : head.getString("status");
            JSONObject arm=head.optJSONObject("arm");
            boolean manipulating=arm!=null && i.mode==ArmControls.HAND;
            if (i.mode==ArmControls.HAND) status=head.optString("task")+(manipulating ? " · "+arm.getString("status") : "");
            long now=SystemClock.elapsedRealtime();
            if (now-sent>350) status=live ? "Live · Delayed" : "Delayed · Motion paused";
            hudKey=head.getString("scene")+"|"+view+"|"+status+"|"+hint+"|"+i.depth+"|"+i.data+"|"+(i.data||i.depth||manipulating ? now/120 : 0);
            if (hudKey.equals(shown)) { hud=null; return; }
            hud=layer;
            hud.eraseColor(Color.TRANSPARENT);
            panel(256,0,768,60);
            text(TITLES[view]+"   ·   "+head.getString("scene")+"   ·   "+status,640,40,27,MINT);
            if (hint) {                               // (after that the signs beside the buttons say it)
                panel(290,837,700,59);
                text("Look at your controllers: each button says what it does",640,875,25,WHITE);
            }
            if (i.depth) {
                Bitmap map=image(packet.bytes,first+second,sizes.getInt(second==0 ? 1 : 2),2);
                panel(1028,100,248,326);
                text(head.optString("depth_title","HEAD DEPTH"),1152,139,23,MINT);
                canvas.drawBitmap(map,null,new Rect(1040,152,1264,376),pen);
                text(head.optString("depth_note","0.25 m   →   4 m+"),1152,410,21,DIM);
            }
            if (i.data) {
                JSONObject data=head.getJSONObject("data");
                panel(1028,444,248,339);
                text("ROBOT",1152,483,23,MINT);
                String[] keys={"x","z","yaw","pitch","lift","gap"};
                String[] units={" m"," m","°","°"," m"," mm"};
                for (int k=0;k<keys.length;k++) {
                    if (!data.has(keys[k])) continue;
                    text(keys[k]+"   "+String.format(Locale.US,k==2||k==3||k==5?"%.0f":"%.2f",
                            data.getDouble(keys[k]))+units[k],1152,530+k*44,23,WHITE);
                }
            }
            if (i.data) {
                panel(4,35,246,204);
                text(fps+" FPS",127,79,30,MINT);
                text(head.optInt("pixels")+" px per eye",127,116,22,WHITE);
                text(filmed ? "H.264" : "JPEG "+head.optInt("quality",87),127,150,21,DIM);
                text("Host "+Math.round(head.optDouble("host_ms",0))+" ms",127,183,21,DIM);
                text("Ready "+(now-sent)+" ms",127,216,21,DIM);
            }
            if (live && head.optBoolean("monitor")) {
                int length=sizes.getInt(sizes.length()-1);
                Bitmap monitor=image(packet.bytes,packet.bytes.length-length,length,3);
                panel(4,260,310,280);
                text("PC CAMERA",159,301,22,MINT);
                canvas.drawBitmap(monitor,null,new Rect(14,312,304,530),pen);
            } else if (manipulating) {
                panel(4,260,246,120);
                int gap=arm.getInt("gap");
                text(gap+" mm gap",127,308,25,MINT);
                text(arm.getInt("contacts")+" of 2 touching",127,350,22,WHITE);
            }
        }
        void dispose() {
            // Pending frames can be dropped before upload. Displayed frames return after upload.
            owner=null;
            if (pool!=null && pool.offer(this)) return;
            for (Bitmap b:buffers) if (b!=null) b.recycle();
            layer.recycle();
        }
    }
}
