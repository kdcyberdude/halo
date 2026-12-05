// Side panels cannot show the microphone prompt; an extension tab can, and the grant then applies to the panel too.
navigator.mediaDevices.getUserMedia({audio: true})
  .then(s => { s.getTracks().forEach(t => t.stop()); document.getElementById('msg').textContent = 'Microphone allowed. You can close this tab.'; })
  .catch(e => { document.getElementById('msg').textContent = 'Microphone not allowed (' + e.name + '). You can still type tasks.'; });
