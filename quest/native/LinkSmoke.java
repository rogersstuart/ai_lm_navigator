package org.robotnavigator.quest;

import java.io.*;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;
import java.util.regex.*;

// Desktop JVM smoke test. Compiled separately and never packaged in the APK.
public class LinkSmoke {
    public static void main(String[] args) throws Exception {
        String ticket = "", trusted=null;
        for (int connection=0; connection<3; connection++) {
            try (Link link = new Link("test", connection==2 ? null : trusted, line -> {
                if (line.startsWith("Enter ")) System.out.println(line.split(" ")[1]);
            })) {
                link.connect(InetAddress.getByName("127.0.0.1"));
                if (trusted!=null && !trusted.equals(link.verified)) throw new AssertionError();
                trusted=link.verified;
                if (args.length!=0 && connection==0) {
                    int gap=0;
                    for (int i=0;i<6;i++) {
                        link.send("{\"client\":\"native-check\",\"view\":\"gripper\",\"ticket\":\""+ticket+"\","
                                +"\"held\":true,\"arm\":{\"mode\":\"hand\",\"pose\":[0,0,0,0,0,0,1,0],"
                                +"\"epoch\":1,\"jaw\":1}}");
                        Link.Header h=link.header();
                        String meta=new String(h.metadata,StandardCharsets.UTF_8);
                        Matcher key=Pattern.compile("\"ticket\":\\s*\"(\\w+)\"").matcher(meta);
                        Matcher width=Pattern.compile("\"gap\":\\s*(\\d+)").matcher(meta);
                        if (!key.find() || !width.find()) throw new AssertionError(meta);
                        ticket=key.group(1);
                        gap=Integer.parseInt(width.group(1));
                        link.pictures(h);
                    }
                    if (gap<=0) throw new AssertionError("No gripper movement over LAN");
                }
                boolean early=false;
                int remaining=6;
                for (String view : new String[]{"eyes","gripper","outside","overhead","god","god","god","god","god","god"}) {
                    String req = "{\"view\":\""+view+"\",\"client\":\"native-check\",\"depth\":true,\"data\":true,"
                            +"\"observer\":{\"pose\":[0,1.6,0,1,0,0,0,1,0]},\"ticket\":\""+ticket+"\"}";
                    if (!early) link.send(req);
                    Link.Header h=link.header();
                    String header=new String(h.metadata,StandardCharsets.UTF_8);
                    Matcher key = Pattern.compile("\"ticket\":\\s*\"(\\w+)\"").matcher(header);
                    Matcher lengths = Pattern.compile("\"sizes\":\\s*\\[([0-9, ]+)\\]").matcher(header);
                    if (!key.find() || !lengths.find() || !header.contains("\""+view+"\""))
                        throw new AssertionError(header);
                    String prior=ticket;
                    ticket=key.group(1);
                    early=view.equals("god") && --remaining>0;
                    if (early) link.send(req.replace(prior,ticket));
                    DataInputStream in=new DataInputStream(new ByteArrayInputStream(link.pictures(h)));
                    String[] sizes=lengths.group(1).split(",");
                    if (sizes.length!=3)
                        throw new AssertionError(header);
                    for (String size : sizes) {
                        byte[] jpeg=in.readNBytes(Integer.parseInt(size.trim()));
                        if (jpeg[0]!=-1 || jpeg[1]!=-40 || jpeg[jpeg.length-1]!=-39) throw new AssertionError();
                    }
                    if (in.available()!=0) throw new AssertionError();
                }
            }
        }
        System.out.println("OK");
    }
}
