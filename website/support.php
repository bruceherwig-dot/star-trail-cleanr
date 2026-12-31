<?php
// Star Trail CleanR Email Support receiver.
// Checks the shared secret, limits repeat sends, and emails the person's note and
// log files to Bruce with their address as Reply-To. Nothing from the note or the
// logs is kept on the server. Prints "sent" only when the mail was accepted.

$DATA_DIR    = '/home/dh_bmigjp/stc_data';
$SECRET_FILE = $DATA_DIR . '/secret.txt';
$RATE_FILE   = $DATA_DIR . '/support_rate.json';
$TO          = 'bruceherwig+startrailcleanr@gmail.com';
$FROM        = 'support@startrailcleanr.com';
$MAX_BYTES   = 2000000;
$PER_SENDER  = 5;      // notes per connection per hour
$PER_DAY     = 100;    // notes per day, everyone together

if (($_SERVER['REQUEST_METHOD'] ?? '') !== 'POST') { http_response_code(405); exit; }

$secret = @trim(@file_get_contents($SECRET_FILE));
if (!$secret) { http_response_code(500); exit; }
$sent = $_SERVER['HTTP_X_STC_KEY'] ?? '';
if (!is_string($sent) || !hash_equals($secret, $sent)) { http_response_code(403); exit; }

$raw = file_get_contents('php://input', false, null, 0, $MAX_BYTES + 1);
if ($raw === false || strlen($raw) > $MAX_BYTES) { http_response_code(413); exit; }
$data = json_decode($raw, true);
if (!is_array($data)) { http_response_code(400); exit; }

$email   = is_string($data['email'] ?? null) ? trim($data['email']) : '';
$message = is_string($data['message'] ?? null) ? trim($data['message']) : '';
// The address goes into a mail header, so no line breaks can get through.
if (!filter_var($email, FILTER_VALIDATE_EMAIL) || preg_match('/[\r\n]/', $email) || $message === '') {
    http_response_code(400); exit;
}

// Repeat-send limit. The connection address is only kept as a salted fingerprint.
$now = time();
$who = hash_hmac('sha256', $_SERVER['REMOTE_ADDR'] ?? '', $secret);
$fh = @fopen($RATE_FILE, 'c+');
if ($fh && flock($fh, LOCK_EX)) {
    $hits = json_decode(stream_get_contents($fh), true);
    if (!is_array($hits)) { $hits = array(); }
    $hits = array_values(array_filter($hits, function ($h) use ($now) { return $h[0] > $now - 86400; }));
    $mine = array_filter($hits, function ($h) use ($now, $who) { return $h[1] === $who && $h[0] > $now - 3600; });
    if (count($mine) >= $PER_SENDER || count($hits) >= $PER_DAY) {
        flock($fh, LOCK_UN); fclose($fh); http_response_code(429); exit;
    }
    $hits[] = array($now, $who);
    ftruncate($fh, 0); rewind($fh); fwrite($fh, json_encode($hits));
    flock($fh, LOCK_UN); fclose($fh);
}

$body = $message . "\n\n---\nFrom: " . $email . "\n";
if (is_array($data['facts'] ?? null)) {
    foreach ($data['facts'] as $k => $v) {
        if (is_scalar($v)) { $body .= $k . ': ' . $v . "\n"; }
    }
}

$boundary = 'stc-' . bin2hex(random_bytes(16));
$mail  = "--$boundary\r\nContent-Type: text/plain; charset=utf-8\r\n";
$mail .= "Content-Transfer-Encoding: base64\r\n\r\n" . chunk_split(base64_encode($body));
$logs = is_array($data['logs'] ?? null) ? array_slice($data['logs'], 0, 8) : array();
foreach ($logs as $log) {
    if (!is_array($log) || !is_string($log['name'] ?? null) || !is_string($log['text'] ?? null)) { continue; }
    $name = preg_replace('/[^A-Za-z0-9._-]/', '_', basename($log['name']));
    $mail .= "--$boundary\r\nContent-Type: text/plain; charset=utf-8; name=\"$name\"\r\n";
    $mail .= "Content-Disposition: attachment; filename=\"$name\"\r\n";
    $mail .= "Content-Transfer-Encoding: base64\r\n\r\n" . chunk_split(base64_encode($log['text']));
}
$mail .= "--$boundary--\r\n";

$headers = implode("\r\n", array(
    "From: Star Trail CleanR <$FROM>",
    "Reply-To: $email",
    'MIME-Version: 1.0',
    "Content-Type: multipart/mixed; boundary=\"$boundary\"",
));

if (!mail($TO, 'Star Trail CleanR support request', $mail, $headers, "-f$FROM")) {
    http_response_code(502); exit;
}
header('Content-Type: text/plain');
echo 'sent';
