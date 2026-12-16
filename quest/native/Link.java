package org.robotnavigator.quest;

import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.security.cert.*;
import java.util.*;
import javax.net.ssl.*;

// Pure Java so discovery, certificate pinning, pairing and framing can also run on a test JVM.
final class Link implements Closeable {
    static final int PORT = 8774;
    interface Status { void show(String line); }
    private final Status status;
    private final String trusted;
    String verified;
    private final String seed;
    private volatile Socket socket;
    private volatile boolean closing;
    private DataInputStream input;
    private DataOutputStream output;

    Link(String seed, String trusted, Status status) {
        this.trusted = trusted;
        this.seed = seed;
        this.status = status;
    }

    static String hex(byte[] bytes) {
        StringBuilder sb = new StringBuilder();
        for (byte b : bytes) sb.append(String.format(Locale.ROOT, "%02x", b & 255));
        return sb.toString();
    }

    static String hash(String value) throws GeneralSecurityException {
        return hex(MessageDigest.getInstance("SHA-256").digest(value.getBytes(StandardCharsets.US_ASCII)));
    }

    void connect(InetAddress testAddress) throws IOException, GeneralSecurityException {
        String nonce = UUID.randomUUID().toString().replace("-", "");
        byte[] request = ("RNQ2 " + nonce).getBytes(StandardCharsets.US_ASCII);
        Set<InetAddress> addresses = new LinkedHashSet<>();
        if (testAddress != null) addresses.add(testAddress);
        else {
            addresses.add(InetAddress.getByName("255.255.255.255"));
            for (NetworkInterface network : Collections.list(NetworkInterface.getNetworkInterfaces())) {
                if (!network.isUp() || network.isLoopback()) continue;
                for (InterfaceAddress addr : network.getInterfaceAddresses())
                    if (addr.getBroadcast() != null) addresses.add(addr.getBroadcast());
            }
        }
        status.show(trusted==null ? "Looking for a PC on Wi-Fi…" : "Looking for saved PC · Hold X + Y to forget");
        try (DatagramSocket udp = new DatagramSocket()) {
            udp.setBroadcast(true);
            long nextProbe=System.nanoTime();
            while (!closing) {
                long now=System.nanoTime();
                if (now-nextProbe>=0) {
                    for (InetAddress address : addresses) {
                        try { udp.send(new DatagramPacket(request, request.length, address, PORT)); }
                        catch (IOException ignored) { /* another interface may still work */ }
                    }
                    nextProbe=now+1_200_000_000L;
                }
                // Other hosts may answer first. Keep listening for the approved
                // PC without sending a new LAN broadcast for every rejected reply.
                udp.setSoTimeout(Math.max(1,(int)((nextProbe-now)/1_000_000L)));
                DatagramPacket p = new DatagramPacket(new byte[256], 256);
                try { udp.receive(p); } catch (SocketTimeoutException ignored) { continue; }
                String[] reply = new String(p.getData(), 0, p.getLength(), StandardCharsets.US_ASCII).split(" ");
                if (p.getPort() != PORT || reply.length != 4 || !reply[0].equals("RNQ2") ||
                    !reply[1].equals(nonce) || !reply[2].matches("[0-9a-f]{64}") ||
                    !reply[3].matches("[A-Za-z0-9_.-]{1,48}")) continue;
                if (trusted!=null && !trusted.equals(reply[2])) continue;
                open(p.getAddress(), reply[2], reply[3]);
                return;
            }
            throw new InterruptedIOException();
        }
    }

    private void open(InetAddress address, String fingerprint, String name)
            throws IOException, GeneralSecurityException {
        SSLContext tls = SSLContext.getInstance("TLS");
        tls.init(null, new TrustManager[]{new X509TrustManager() {
            public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
            public void checkClientTrusted(X509Certificate[] chain, String type) throws CertificateException {
                throw new CertificateException();
            }
            public void checkServerTrusted(X509Certificate[] chain, String type) throws CertificateException {
                try {
                    if (chain.length != 1 || !fingerprint.equals(hex(MessageDigest.getInstance("SHA-256")
                            .digest(chain[0].getEncoded())))) throw new CertificateException("PC changed");
                } catch (NoSuchAlgorithmException e) { throw new CertificateException(e); }
            }
        }}, null);
        SSLSocket s = (SSLSocket)tls.getSocketFactory().createSocket();
        socket = s;
        if (closing) { s.close(); throw new InterruptedIOException(); }
        s.connect(new InetSocketAddress(address, PORT), 2500);
        s.setTcpNoDelay(true);
        s.setSoTimeout(5000);
        s.startHandshake();
        input = new DataInputStream(s.getInputStream());
        output = new DataOutputStream(new BufferedOutputStream(s.getOutputStream(), 4096));
        String token = hash(seed + fingerprint);
        output.write(token.getBytes(StandardCharsets.US_ASCII));
        output.writeByte(trusted==null ? 'P' : 'R');
        output.flush();
        int ack = input.read();
        if (ack == '?') {
            String code = UUID.randomUUID().toString().substring(0,6).toUpperCase(Locale.ROOT);
            String salt = UUID.randomUUID().toString().replace("-","");
            output.writeBytes(hash(fingerprint+token+code+salt));
            output.flush();
            status.show("Enter " + code + " on " + name);
            s.setSoTimeout(120000);
            if (input.read()!='=') throw new IOException("PC declined pairing");
            byte[] answer=new byte[6];
            input.readFully(answer);
            if (!MessageDigest.isEqual(answer,code.getBytes(StandardCharsets.US_ASCII)))
                throw new IOException("PC code incorrect · Retrying…");
            output.writeBytes(salt);
            output.flush();
            ack = input.read();
        } else if (trusted==null) {
            throw new IOException("PC needs pairing · Retrying…");
        }
        if (ack != '+') throw new IOException("PC rejected this headset · Check pairing");
        verified=fingerprint;
        s.setSoTimeout(6000);
        status.show("Connected to " + name);
    }

    void send(String request) throws IOException {
        byte[] encoded = request.getBytes(StandardCharsets.UTF_8);
        output.writeInt(encoded.length);
        output.write(encoded);
        output.flush();
    }

    static final class Header {
        final byte[] metadata;
        final int size;
        Header(byte[] metadata, int size) { this.metadata=metadata; this.size=size; }
    }

    Header header() throws IOException {
        int size = input.readInt();
        if (size < 0) throw new IOException("PC busy or camera unavailable");
        if (size < 6 || size > 8_000_000) throw new IOException("Invalid frame");
        int count = input.readInt();
        if (count < 2 || count > 16384 || count+4 > size) throw new IOException("Invalid metadata");
        byte[] metadata = new byte[count];
        input.readFully(metadata);
        return new Header(metadata,size-count-4);
    }

    byte[] pictures(Header head) throws IOException {
        byte[] packet = new byte[head.size];
        input.readFully(packet);
        return packet;
    }

    public void close() {
        closing = true;
        try { if (socket != null) socket.close(); } catch (IOException ignored) {}
    }
}
