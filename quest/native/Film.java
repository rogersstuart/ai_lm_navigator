package org.robotnavigator.quest;

import android.graphics.SurfaceTexture;
import android.media.MediaCodec;
import android.media.MediaFormat;
import android.util.Log;
import android.view.Surface;
import java.nio.ByteBuffer;
import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.atomic.AtomicInteger;

// The H.264 pictures from the PC, unpacked by the headset's video chip straight into a texture. Every picture needs the
// one before it, so none may be skipped here; only the newest one that is ready gets shown.
final class Film<T> {
    private final SurfaceTexture texture;
    private final Surface surface;
    private final AtomicInteger arrived=new AtomicInteger();
    private final ConcurrentSkipListMap<Long,T> waiting=new ConcurrentSkipListMap<>();      // what belongs to each picture
    private MediaCodec codec;
    private Thread output;
    private int width;
    private long number;
    final float[] matrix=new float[16];

    // On the thread that draws: `name` is a texture there.
    Film(int name) {
        texture=new SurfaceTexture(name);
        texture.setOnFrameAvailableListener(t -> arrived.incrementAndGet());
        surface=new Surface(texture);
    }

    // `about` comes back from newest() together with this picture. `whole`: it needs none before it.
    synchronized void add(byte[] data,int offset,int length,int size,boolean whole,T about) throws Exception {
        if (codec==null || width!=size) {
            if (!whole) throw new IllegalStateException("a whole picture is needed first");
            close();
            width=size;
            MediaFormat format=MediaFormat.createVideoFormat("video/avc",2*size,size);
            format.setInteger(MediaFormat.KEY_LOW_LATENCY,1);
            format.setInteger(MediaFormat.KEY_PRIORITY,0);
            format.setInteger(MediaFormat.KEY_OPERATING_RATE,120);
            format.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE,4_000_000);
            format.setInteger(MediaFormat.KEY_COLOR_STANDARD,MediaFormat.COLOR_STANDARD_BT601_NTSC);
            format.setInteger(MediaFormat.KEY_COLOR_RANGE,MediaFormat.COLOR_RANGE_LIMITED);
            format.setInteger(MediaFormat.KEY_COLOR_TRANSFER,MediaFormat.COLOR_TRANSFER_SDR_VIDEO);
            MediaCodec c=MediaCodec.createDecoderByType("video/avc");
            c.configure(format,surface,null,0);
            c.start();
            codec=c;
            Log.i("Navigator","film: "+c.getName()+" "+2*size+" x "+size);
            output=new Thread(() -> show(c),"Navigator film");
            output.start();
        }
        int slot=codec.dequeueInputBuffer(200_000);
        if (slot<0) throw new IllegalStateException("the video chip does not keep up");
        ByteBuffer in=codec.getInputBuffer(slot);
        in.clear();
        in.put(data,offset,length);
        long time=++number*1000;                      // (microseconds; it comes out with the picture again)
        waiting.put(time,about);
        codec.queueInputBuffer(slot,0,length,time,0);
    }

    private void show(MediaCodec c) {
        MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();
        try {
            while (c==codec) {
                int slot=c.dequeueOutputBuffer(info,100_000);
                if (slot>=0) c.releaseOutputBuffer(slot,info.presentationTimeUs*1000);
            }
        } catch (IllegalStateException ended) { /* closed, or broken: add() will say so */ }
    }

    // On the thread that draws: the newest picture is in the texture now; what belongs to it, or null if there is none.
    T newest(java.util.function.Consumer<T> skipped) {
        int n=arrived.getAndSet(0);
        if (n==0) return null;
        while (n-->0) texture.updateTexImage();
        texture.getTransformMatrix(matrix);
        long time=texture.getTimestamp()/1000;
        T about=waiting.remove(time);
        while (!waiting.isEmpty() && waiting.firstKey()<time) skipped.accept(waiting.pollFirstEntry().getValue());
        return about;
    }

    synchronized void close() {
        MediaCodec c=codec;
        codec=null;
        if (c==null) return;
        try {
            if (output!=null) output.join(500);
            c.stop();
        } catch (Exception ignored) { /* it is going away anyway */ }
        c.release();
        waiting.clear();
    }
}
