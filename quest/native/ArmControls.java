package org.robotnavigator.quest;

// One local clutch per uninterrupted controller hold. The server uses the serial
// to discard old hand origins even if a release occurs between network frames.
final class ArmControls {
    static final int OFF=0, HAND=1;                   // HAND: the person has taken over
    int mode, epoch;
    private boolean armed, engaged;
    private int lastPreset;

    void cancel() {
        armed=engaged=false;
    }

    void cycle() {
        mode=1-mode;
        cancel();
    }

    boolean sample(float[] v, boolean enabled, int buttons) {
        if (!enabled || mode==OFF || v[6]<0 || v[22]<0 || v[23]<0) {
            cancel();
            return false;
        }
        if (v[22]<.25f) {
            engaged=false;
            armed=v[6]<.25f && v[23]<.25f && (buttons&3)==0;
        }
        if (v[22]<.55f || !armed) {
            engaged=false;
            return false;
        }
        int preset=buttons&3;
        if (!engaged || preset!=lastPreset) epoch++;
        lastPreset=preset;
        engaged=true;
        return true;
    }

    static double axis(float x) {
        return Math.copySign(Math.max(0, Math.min(1,(Math.abs(x)-.15)/.85)), x);
    }
}
