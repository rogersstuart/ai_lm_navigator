package org.robotnavigator.quest;

// Desktop JVM, separate from the APK.
public final class ArmSmoke {
    public static void main(String[] args) {
        ArmControls c=new ArmControls();
        float[] v=new float[31];
        c.cycle();
        assert c.mode==ArmControls.HAND;
        v[22]=1;
        assert !c.sample(v,true,0);
        v[22]=0;
        assert !c.sample(v,true,0);
        v[22]=1;
        assert c.sample(v,true,0);
        int first=c.epoch;
        assert c.sample(v,true,0) && c.epoch==first;
        assert c.sample(v,true,1) && c.epoch!=first;
        assert !c.sample(v,false,0);
        assert !c.sample(v,true,0);
        v[22]=0;
        c.sample(v,true,0);
        v[22]=1;
        assert c.sample(v,true,0);
        v[22]=-1;
        assert !c.sample(v,true,0);
        v[22]=1;
        assert !c.sample(v,true,0);
        c.cycle();
        assert c.mode==ArmControls.OFF;
        assert !c.sample(v,true,0);
    }
}
