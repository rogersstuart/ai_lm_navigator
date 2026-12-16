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
        assert c.mode==ArmControls.JOINTS;
        v[2]=1; v[3]=-1; v[4]=-1; v[5]=1;
        double[] joints=ArmControls.joints(v,false);
        assert joints[0]==0 && joints[1]==-1 && joints[2]==1 && joints[3]==1 && joints[4]==-1 && joints[5]==0;
        joints=ArmControls.joints(v,true);
        assert joints[0]==-1 && joints[1]==0 && joints[2]==0 && joints[5]==1;
        c.cycle();
        assert c.mode==ArmControls.DRIVE;
        assert !c.sample(v,true,0);
    }
}
