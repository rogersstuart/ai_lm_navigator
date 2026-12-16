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
    private final ArrayBlockingQueue<Packet> latest = new ArrayBlockingQueue<>(1);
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
    private boolean depth, data, snapped, released, settings, adjusting;
    private volatile boolean readOnly, hasArm;
    private final ArmControls armControls=new ArmControls();
    private float hudDistance, hudScale;
    private Bitmap menuUpdate;
    private String shownMessage = "";

    @Override protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        hudDistance=getPreferences(0).getFloat("distance",2.4f);
        hudScale=getPreferences(0).getFloat("scale",1f);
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
        JSONObject request(String client, String ticket) throws JSONException {
            JSONObject q = new JSONObject().put("client",client).put("ticket",ticket).put("view",VIEWS[view])
                    .put("depth",depth).put("data",data);
            if (view == 4) {
                JSONArray pose = new JSONArray();
                for (int i=7;i<16;i++) pose.put((double)state[i]);
                JSONObject observer=new JSONObject().put("pose",pose).put("ipd",state[16]).put("extent",state[21])
                    .put("side",axis(state[2])).put("forward",axis(state[3]))
                    .put("snap",snap).put("reset",reset).put("pick",pick).put("stop",stop);
                if (state[34]!=0 || state[35]!=0 || state[36]!=0) {
                    JSONArray aim=new JSONArray();
                    for (int i=31;i<37;i++) aim.put((double)state[i]);
                    observer.put("aim",aim);
                }
                q.put("observer",observer);
            } else if (mode!=ArmControls.DRIVE && held && ticket!=null) {
                int buttons=(int)state[1];
                boolean hand=mode==ArmControls.HAND, modifier=(buttons&16)!=0;
                JSONObject a=new JSONObject().put("mode",hand?"hand":"joints").put("epoch",epoch)
                        .put("jaw",axis(state[23])-axis(state[6])).put("slow",hand && modifier);
                if ((buttons&3)==1) a.put("preset","ready");
                if ((buttons&3)==2) a.put("preset","fold");
                JSONArray values=new JSONArray();
                if (hand) {
                    for (int k=24;k<=30;k++) values.put((double)state[k]);
                    values.put(Math.atan2(-state[12],state[10]));
                    a.put("pose",values);
                } else {
                    for (double x:ArmControls.joints(state,modifier)) values.put(x);
                    a.put("axes",values);
                }
                q.put("arm",a).put("held",true);
            } else if (held && ticket != null) {
                q.put("held",true).put("turn",axis(state[2])).put("drive",axis(state[3]))
                    .put("tilt",-axis(state[5]));
            }
            return q;
        }
    }
    private static double axis(float x) {
        return ArmControls.axis(x);
    }

    // A local layer remains responsive while an eye pair is still in flight.
    private void settingsInput(float[] v, int edge) {
        boolean redraw=(edge & 32)!=0;
        if (redraw) settings=!settings;
        if (!settings) return;
        float x=v[4], y=v[5];
        if (Math.max(Math.abs(x),Math.abs(y))<.3f) adjusting=false;
        if ((edge & 1)!=0 || (!adjusting && Math.max(Math.abs(x),Math.abs(y))>.7f)) {
            if ((edge & 1)!=0) { hudDistance=2.4f; hudScale=1f; }
            else if (Math.abs(x)>Math.abs(y))
                hudDistance=Math.min(4f,Math.max(1.2f,hudDistance+Math.copySign(.2f,x)));
            else hudScale=Math.min(1.3f,Math.max(.7f,hudScale+Math.copySign(.1f,y)));
            adjusting=redraw=true;
            getPreferences(0).edit().putFloat("distance",hudDistance).putFloat("scale",hudScale).apply();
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
        c.drawText("DISPLAY",400,67,p);
        p.setColor(Frame.WHITE); p.setTextSize(39);
        c.drawText(String.format(Locale.US,"←   Distance    %.1f m   →",hudDistance),400,152,p);
        c.drawText("↓   HUD size    "+Math.round(hudScale*100)+"%   ↑",400,222,p);
        p.setColor(Frame.DIM); p.setTextSize(27);
        c.drawText("Flick the right stick to adjust    ·    A to reset",400,308,p);
        c.drawText("Click the right stick to close",400,372,p);
        menuUpdate=menu;
    }

    // Called once per compositor frame. Controller polling never waits for a network reply.
    private Frame sample(float[] v) {
        long now = SystemClock.elapsedRealtime();
        boolean active = resumed && v[0] > 0;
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
        if (!hasArm || readOnly) armControls.mode=ArmControls.DRIVE;
        if (active) {
            if ((edge & 64)!=0 && hasArm && !readOnly && view!=4) {
                armControls.cycle();
                released=false;
            }
            if (armControls.mode!=ArmControls.DRIVE && v[22]>.25f && view!=4) edge &= ~3;
            if ((edge & 1)!=0) {
                view = (view+1)%VIEWS.length;
                reset++;
                armControls.cancel();
                released = triggerReady = false;
            }
            if ((edge & 2)!=0) depth = !depth;
            if ((edge & 4)!=0) data = !data;
            if ((edge & 8)!=0) reset++;
            if (view==4 && (edge & 16)!=0) stop++;
            // In the room the trigger means: this one. Only a fresh pull counts.
            if (v[6]>=0 && v[6]<.25f) triggerReady=true;
            if (v[6]<0 || settings) triggerReady=false;
            if (view==4 && triggerReady && v[6]>.7f) {
                triggerReady=false;
                if (connected && now-lastFresh<=350) pick++;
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
            i.mode=view==4 ? ArmControls.DRIVE : armControls.mode;
            boolean canMove=connected && !readOnly && view!=4 && !settings && now-lastFresh<=350;
            boolean engaged=armControls.sample(v,canMove && hasArm,buttons);
            i.epoch=armControls.epoch;
            i.held=canMove && (i.mode==ArmControls.DRIVE ? released && v[6]>.65f : engaged);
            i.time = now;
            i.state = v.clone();
            input = i;
        } else input = null;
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
                if (packet==null || packet.owner!=link || SystemClock.elapsedRealtime()-packet.sent>2000) continue;
                Frame f=reusable.poll();
                if (f==null) f=new Frame(reusable);
                f.decode(packet, rightEye, fps, shownHUD);
                if (packet.owner!=link) { f.dispose(); continue; }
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
                Input requested=null;
                long sent=0;
                while (resumed && !destroyed) {
                    if (requested==null) {
                        requested=recentInput();
                        if (requested==null) { ticket=null; SystemClock.sleep(8); continue; }
                        sent=SystemClock.elapsedRealtime();
                        if (sent-lastFresh>350) ticket=null;
                        current.send(requested.request(client,ticket).toString());
                    }
                    Link.Header header=current.header();
                    JSONObject head=new JSONObject(new String(header.metadata,StandardCharsets.UTF_8));
                    readOnly=head.optBoolean("live");
                    hasArm=head.optJSONObject("arm")!=null && !readOnly;
                    ticket=head.getString("ticket");
                    reach=(float)head.optDouble("reach",0);
                    JSONObject hover=head.optJSONObject("hover");
                    hoverGood=hover!=null && hover.optBoolean("ok");
                    Input completed=requested;
                    long start=sent;
                    requested=null;
                    // For observer video, let the PC render the next pose while Wi-Fi
                    // delivers the current image. Never speculate a manual drive command.
                    Input next=recentInput();
                    if (next!=null && next.view==4 && completed.view==4
                            && SystemClock.elapsedRealtime()-lastFresh<300) {
                        sent=SystemClock.elapsedRealtime();
                        current.send(next.request(client,ticket).toString());
                        requested=next;
                    }
                    Packet packet=new Packet(current,completed,start,head,current.pictures(header));
                    connected=true;
                    if (!latest.offer(packet)) { latest.poll(); latest.offer(packet); }
                    // Pace fast sources near the display rate without a 40 ms frame floor.
                    long delay=14-(packet.received-start);
                    if (delay>0) SystemClock.sleep(delay);
                }
            } catch (Exception e) {
                message = e instanceof IOException && e.getMessage()!=null && e.getMessage().startsWith("PC ")
                        ? e.getMessage() : "Disconnected · Retrying…";
                if (resumed) Log.w("Navigator", "Connection interrupted", e);
            } finally {
                connected=hasArm=false;
                lastFresh=0;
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
            int first=sizes.getInt(0), second=head.optBoolean("stereo", god || view==0)?sizes.getInt(1):0;
            Future<Bitmap> other=second==0 ? null : decoder.submit(() -> image(packet.bytes,first,second,1));
            left=image(packet.bytes,0,first,0);
            right=other==null ? null : other.get();
            String status=live ? head.getString("coverage") : god ? head.getString("task") : head.getString("status");
            JSONObject arm=head.optJSONObject("arm");
            boolean manipulating=arm!=null && !god && i.mode!=ArmControls.DRIVE;
            boolean hand=i.mode==ArmControls.HAND;
            if (manipulating) status=(hand ? "Hand" : "Joints")+" · "+arm.getString("status");
            else if (arm!=null && !god && !arm.getBoolean("folded")) status="Fold arm to drive";
            long now=SystemClock.elapsedRealtime();
            if (now-sent>350) status=live ? "Live · Delayed" : "Delayed · Motion paused";
            hudKey=head.getString("scene")+"|"+view+"|"+status+"|"+i.depth+"|"+i.data+"|"+(i.data||i.depth||manipulating ? now/120 : 0);
            if (hudKey.equals(shown)) { hud=null; return; }
            hud=layer;
            hud.eraseColor(Color.TRANSPARENT);
            panel(256,0,768,60);
            text(TITLES[view]+"   ·   "+head.getString("scene")+"   ·   "+status,640,40,27,MINT);
            panel(150,837,980,59);
            String controls=manipulating ? "L3  Mode    A  Camera    B  Depth    X  Data    Y  Center" : god ? "Trigger  Pick up    A  Cameras    Y  Find robot    B  Depth    X  Data" :
                    live ? "A  Camera    Y  Recenter    B  Depth    X  Data" :
                    (arm!=null ? "L3  Arm    " : "")+"A  Camera    B  Depth    X  Data    RT  Drive";
            text(controls+"    ·    R3  Settings",640,875,23,WHITE);
            if (i.depth) {
                Bitmap map=image(packet.bytes,first+second,sizes.getInt(second==0 ? 1 : 2),2);
                panel(1028,100,248,326);
                text("HEAD DEPTH",1152,139,23,MINT);
                canvas.drawBitmap(map,null,new Rect(1040,152,1264,376),pen);
                text("0.25 m   →   4 m+",1152,410,21,DIM);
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
                text(left.getWidth()+" px per eye",127,116,22,WHITE);
                text("JPEG "+head.optInt("quality",87),127,150,21,DIM);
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
                panel(4,252,246,554);
                text(hand ? "HAND" : "JOINTS",127,291,24,MINT);
                String[] guide={"Hold right grip","RT  Close   LT  Open","Grip + A  Ready","Grip + B  Fold",
                    hand ? "Move + rotate" : "L  Shoulder / elbow",
                    hand ? "right controller" : "R  Yaw / pitch",
                    hand ? "Left grip  Fine" : "LG + L  Roll / lift"};
                for (int j=0;j<guide.length;j++) text(guide[j],127,331+j*36,21,WHITE);
                JSONArray joints=arm.getJSONArray("joints");
                text(String.format(Locale.US,"Lift %.0f mm",1000*joints.getDouble(0)),127,607,21,DIM);
                text(String.format(Locale.US,"S %.0f°   E %.0f°",joints.getDouble(1),joints.getDouble(2)),127,642,21,DIM);
                text(String.format(Locale.US,"%.0f° / %.0f° / %.0f°",joints.getDouble(3),joints.getDouble(4),
                        joints.getDouble(5)),127,677,20,DIM);
                int gap=arm.getInt("gap");
                text(gap+" mm gap",127,726,25,MINT);
                text(arm.getInt("contacts")+" / 2 in contact",127,772,22,WHITE);
            } else if (!god && !live) {
                panel(4,260,246,340);
                text("TOUCH",127,307,24,MINT);
                String[] guide={"Left stick", "Drive / turn", "Right stick", "Tilt camera", "Hold RT to move"};
                for (int j=0;j<guide.length;j++) text(guide[j],127,361+46*j,22,j%2==0 ? WHITE : DIM);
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
